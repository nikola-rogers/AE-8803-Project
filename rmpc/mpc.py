"""Trajectory-tracking MPC for one GRITSBot, with an optional learned residual.

Prediction model (proposal eq. 1):
    x_{i+1} = f(x_i, u_i) + R(theta_i) * r(z_i) * DT
with r = None for the nominal baseline. Everything else (cost, horizon,
constraints, solver) is identical between the baseline and the residual
controllers, so any tracking improvement comes from the learned model.

Cost over horizon H:
    sum_{i=1..H} |x_i - x_ref_i|^2_Q (terminal x Qf_scale)
  + sum_{i=0..H-1} |u_i - u_ref_i|^2_R + |u_i - u_{i-1}|^2_Rd
Constraints: wheel-speed limits and |w| <= pi (dynamics.wheel_limit_rows).
When forward_speed_max is set, every planned command also satisfies
0 <= v <= forward_speed_max.

Backends
  "sqp"    (default) real-time-iteration SQP: linearize about the shifted
           previous solution, condense, solve one QP with cvxopt. Needs only
           numpy + cvxopt, both of which the Robotarium already uses.
  "casadi" full NMPC with IPOPT (multiple shooting). Needs casadi.
"""
import time
from dataclasses import dataclass

import numpy as np

from rmpc.dynamics import DT, f_nominal, jacobians_nominal, wrap_angle, wheel_limit_rows, project_to_limits
from rmpc.features import make_features, make_history_features, measured_velocity, residual_to_world_step


@dataclass
class MPCConfig:
    # Weights tuned in the perturbed sim (scripts/sim_pipeline.py). Keep r_v/r_w
    # ~0: penalizing u - u_ref anchors the commands to the NOMINAL feed-forward,
    # which is exactly what is wrong when the robot slips, and it masked the
    # benefit of the residual. The rate penalty rd_* keeps the QP well-posed.
    horizon: int = 15
    q_pos: float = 3000.0
    q_th: float = 1.0
    qf_scale: float = 1.0
    r_v: float = 0.0
    r_w: float = 0.0
    rd_v: float = 20.0
    rd_w: float = 0.1
    trust_v: float = 0.0       # max change per SQP iteration; 0 = off (sqp backend)
    trust_w: float = 0.0
    omega_rows: bool = True    # include |w| <= pi rows (barrier clips there)
    return_prediction: bool = False   # extra rollout to return x_pred (debug/plots)
    n_iter: int = 1            # SQP iterations per control step (RTI = 1)
    fd_v: float = 2e-3         # finite-difference steps for residual Jacobians
    fd_w: float = 2e-2
    forward_speed_max: float | None = None  # m/s; enables forward-only commands


def _mpc_limit_rows(forward_speed_max, omega_rows=True):
    G, h = wheel_limit_rows()
    if not omega_rows:
        G, h = G[:4], h[:4]
    if forward_speed_max is not None:
        G = np.vstack([G, [1.0, 0.0], [-1.0, 0.0]])
        h = np.append(h, [forward_speed_max, 0.0])
    return G, h


def _project_mpc_plan(U, forward_speed_max):
    if forward_speed_max is not None:
        U = U.copy()
        U[:, 0] = np.clip(U[:, 0], 0.0, forward_speed_max)
    return project_to_limits(U)


def rollout(x0, U, u_prev, v_meas0, residual=None, dt=DT, u_history=None):
    """Roll out the motion model with any fixed effective command history."""
    H = len(U)
    X = np.empty((H + 1, 3))
    if u_history is not None:
        u_history = np.asarray(u_history, dtype=float)
    feature_count = 6 if u_history is None else 4 + u_history.size
    Z = np.empty((H, feature_count))
    Y = np.zeros((H, 3))
    X[0] = x0
    vm = np.asarray(v_meas0, float)
    up = np.asarray(u_prev, float)
    for i in range(H):
        if u_history is None:
            Z[i] = make_features(vm, U[i], up)
        else:
            commands = np.vstack((U[i], u_history))
            Z[i] = make_history_features(vm, commands)
            u_history = commands[:-1]
        nxt = f_nominal(X[i], U[i], dt)
        if residual is not None:
            Y[i] = residual.mean(Z[i:i + 1])[0]
            nxt = nxt + residual_to_world_step(X[i, 2], Y[i], dt)
            nxt[2] = wrap_angle(nxt[2])
        X[i + 1] = nxt
        vm = measured_velocity(X[i], X[i + 1], dt)
        up = U[i]
    return X, Z, Y


class MPC:
    def __init__(self, cfg=None, residual=None, backend="sqp"):
        self.cfg = cfg or MPCConfig()
        self.residual = residual
        self.backend = backend
        self._U = None
        self._casadi = None
        if backend == "casadi":
            if getattr(residual, "command_history", 1) > 1:
                raise ValueError("multi-command residuals require the SQP backend")
            self._casadi = _CasadiNMPC(self.cfg, residual)
        elif backend != "sqp":
            raise ValueError(backend)

    def reset(self):
        self._U = None
        if self._casadi is not None:
            self._casadi.reset()

    # ------------------------------------------------------------------
    def __call__(self, x0, u_prev, v_meas0, x_ref, u_ref, u_history=None):
        """x0 (3,), u_prev (2,), v_meas0 (2,), x_ref (H+1,3), u_ref (H,2).

        Returns (u0 (2,), info) where info has ok, solve_ms, x_pred, u_pred.
        """
        t0 = time.perf_counter()
        H = self.cfg.horizon
        if self._U is None:
            self._U = np.array(u_ref, float)
        if self.cfg.forward_speed_max is not None:
            self._U = _project_mpc_plan(self._U, self.cfg.forward_speed_max)
        if self.backend == "casadi":
            U, X, ok = self._casadi.solve(x0, u_prev, v_meas0, x_ref, u_ref, self._U)
        else:
            U = self._U
            ok = True
            for _ in range(self.cfg.n_iter):
                U, ok_i = self._sqp_step(x0, u_prev, v_meas0, x_ref, u_ref, U, u_history)
                ok = ok and ok_i
            X = rollout(x0, U, u_prev, v_meas0, self.residual, u_history=u_history)[0] if self.cfg.return_prediction else None
        # shift warm start
        self._U = np.vstack([U[1:], u_ref[-1:]]) if H > 1 else U.copy()
        info = dict(ok=ok, solve_ms=1e3 * (time.perf_counter() - t0), x_pred=X, u_pred=U)
        return U[0].copy(), info

    # ------------------------------------------------------------------
    def _sqp_step(self, x0, u_prev, v_meas0, x_ref, u_ref, Ubar, u_history=None):
        c = self.cfg
        H = len(Ubar)
        nU = 2 * H
        Xbar, Z, _ = rollout(x0, Ubar, u_prev, v_meas0, self.residual, u_history=u_history)
        older_count = (Z.shape[1] - 6) // 2
        older_commands = np.zeros((H, older_count, 3, 2))

        # --- linearization:
        #   dx_{i+1} = A_i dx_i + B_i du_i + C_i du_{i-1} + K_i dvm_i
        #              + derivatives of older commands when included in the model
        #   dvm_i    = Jc_i dx_i + Jp_i dx_{i-1}          (i >= 1; vm_0 is measured)
        # The vm path matters: with actuator lag, part of each command's effect
        # reaches later steps through the achieved velocity in z.
        A = np.empty((H, 3, 3))
        B = np.empty((H, 3, 2))
        C = np.zeros((H, 3, 2))
        K = np.zeros((H, 3, 2))
        for i in range(H):
            A[i], B[i] = jacobians_nominal(Xbar[i], Ubar[i])
        if self.residual is not None:
            dYdu, dYdup, dYdvm, Y = self._residual_jacobians(Z)
            if older_count:
                older_derivatives = self._older_residual_jacobians(Z, Y)
            for i in range(H):
                th = Xbar[i, 2]
                cth, sth = np.cos(th), np.sin(th)
                Rm = np.array([[cth, -sth, 0.0], [sth, cth, 0.0], [0.0, 0.0, 1.0]])
                dR = np.array([[-sth, -cth, 0.0], [cth, -sth, 0.0], [0.0, 0.0, 0.0]])
                A[i][:, 2] += dR @ Y[i] * DT
                B[i] += Rm @ dYdu[i] * DT
                if i > 0:
                    C[i] = Rm @ dYdup[i] * DT
                    K[i] = Rm @ dYdvm[i] * DT
                if older_count:
                    older_commands[i] = Rm @ older_derivatives[i] * DT

        # --- condense: dx_i = S_i du
        S = np.zeros((H + 1, 3, nU))
        for i in range(H):
            S[i + 1] = A[i] @ S[i]
            S[i + 1][:, 2 * i:2 * i + 2] += B[i]
            if i > 0:
                S[i + 1][:, 2 * i - 2:2 * i] += C[i]
                for lag, derivative in enumerate(older_commands[i], start=2):
                    if lag > i:
                        break
                    index = 2 * (i - lag)
                    S[i + 1][:, index:index + 2] += derivative
                if self.residual is not None:
                    Jc, Jp = _measured_velocity_jacobians(Xbar[i - 1], Xbar[i])
                    S[i + 1] += K[i] @ (Jc @ S[i] + Jp @ S[i - 1])

        # --- cost
        Qd = np.array([c.q_pos, c.q_pos, c.q_th])
        P = np.zeros((nU, nU))
        q = np.zeros(nU)
        for i in range(1, H + 1):
            e = Xbar[i] - x_ref[i]
            e[2] = wrap_angle(e[2])
            w = Qd * (c.qf_scale if i == H else 1.0)
            Si = S[i]
            P += Si.T @ (w[:, None] * Si)
            q += Si.T @ (w * e)
        Rd = np.tile([c.r_v, c.r_w], H)
        P += np.diag(Rd)
        q += Rd * (Ubar - u_ref).ravel()
        # rate penalty: D u - d0
        D = np.eye(nU) - np.eye(nU, k=-2)
        d0 = np.zeros(nU)
        d0[:2] = u_prev
        Wd = np.tile([c.rd_v, c.rd_w], H)
        P += D.T @ (Wd[:, None] * D)
        q += D.T @ (Wd * (D @ Ubar.ravel() - d0))

        # --- constraints: G(u_bar + du) <= h, and trust region
        G1, h1 = _mpc_limit_rows(c.forward_speed_max, c.omega_rows)
        G = np.zeros((len(h1) * H, nU))
        h = np.zeros(len(h1) * H)
        for i in range(H):
            G[i * len(h1):(i + 1) * len(h1), 2 * i:2 * i + 2] = G1
            h[i * len(h1):(i + 1) * len(h1)] = h1 - G1 @ Ubar[i]
        if c.trust_v > 0 and c.trust_w > 0:
            tr = np.tile([c.trust_v, c.trust_w], H)
            G = np.vstack([G, np.eye(nU), -np.eye(nU)])
            h = np.concatenate([h, tr, tr])

        du, ok = _solve_qp(0.5 * (P + P.T), q, G, h)
        U = Ubar + du.reshape(H, 2)
        U = _project_mpc_plan(U, c.forward_speed_max)
        return U, ok

    def _older_residual_jacobians(self, Z, baseline):
        """Derivative blocks for commands two or more steps in the past."""
        horizon, features = Z.shape
        older_count = (features - 6) // 2
        increments = np.tile([self.cfg.fd_v, self.cfg.fd_w], older_count)
        shifts = np.zeros((len(increments), features))
        shifts[np.arange(len(increments)), np.arange(6, features)] = increments
        batch = Z[None, :, :] + shifts[:, None, :]
        perturbed = self.residual.mean(batch.reshape(-1, features)).reshape(-1, horizon, 3)
        deriv = (perturbed - baseline[None, :, :]) / increments[:, None, None]
        return deriv.reshape(older_count, 2, horizon, 3).transpose(2, 0, 3, 1)

    def _residual_jacobians(self, Z):
        """Finite-difference dY/du_i, dY/du_{i-1}, dY/dvm_i at every horizon step (batched)."""
        c = self.cfg
        H = len(Z)
        steps = [(2, c.fd_v), (3, c.fd_w), (4, c.fd_v), (5, c.fd_w), (0, c.fd_v), (1, c.fd_w)]
        batch = [Z]
        for col, eps in steps:
            Zp = Z.copy()
            Zp[:, col] += eps
            batch.append(Zp)
        Yall = self.residual.mean(np.vstack(batch)).reshape(len(batch), H, 3)
        Y0 = Yall[0]
        J = [(Yall[k + 1] - Y0) / eps for k, (_, eps) in enumerate(steps)]
        dYdu = np.stack([J[0], J[1]], axis=-1)     # (H,3,2)
        dYdup = np.stack([J[2], J[3]], axis=-1)
        dYdvm = np.stack([J[4], J[5]], axis=-1)
        return dYdu, dYdup, dYdvm, Y0


def _measured_velocity_jacobians(x_prev, x, dt=DT):
    """d(vm)/dx and d(vm)/dx_prev for features.measured_velocity, each (2,3)."""
    cp, sp = np.cos(x_prev[2]), np.sin(x_prev[2])
    dx, dy = x[0] - x_prev[0], x[1] - x_prev[1]
    Jc = np.array([[cp, sp, 0.0], [0.0, 0.0, 1.0]]) / dt
    Jp = np.array([[-cp, -sp, -sp * dx + cp * dy], [0.0, 0.0, -1.0]]) / dt
    return Jc, Jp


def _solve_qp(P, q, G, h):
    try:
        import cvxopt
        cvxopt.solvers.options["show_progress"] = False
        cvxopt.solvers.options["abstol"] = 1e-8
        cvxopt.solvers.options["reltol"] = 1e-7
        cvxopt.solvers.options["feastol"] = 1e-8
        sol = cvxopt.solvers.qp(cvxopt.matrix(P), cvxopt.matrix(q), cvxopt.matrix(G), cvxopt.matrix(h))
        x = np.array(sol["x"]).ravel()
        return x, sol["status"] == "optimal"
    except ImportError:
        # Unconstrained Newton step; caller projects onto limits.
        return np.linalg.solve(P + 1e-9 * np.eye(len(q)), -q), False
    except ValueError:
        return np.zeros(len(q)), False


# ===================================================================== CasADi NMPC

class _CasadiNMPC:
    def __init__(self, cfg, residual):
        import casadi as ca
        self.ca = ca
        self.forward_speed_max = cfg.forward_speed_max
        H = cfg.horizon
        opti = ca.Opti()
        X = opti.variable(3, H + 1)
        U = opti.variable(2, H)
        p_x0 = opti.parameter(3)
        p_up = opti.parameter(2)
        p_vm = opti.parameter(2)
        p_xr = opti.parameter(3, H + 1)
        p_ur = opti.parameter(2, H)

        opti.subject_to(X[:, 0] == p_x0)
        vm = p_vm
        up = p_up
        G1, h1 = _mpc_limit_rows(self.forward_speed_max)
        cost = 0
        for i in range(H):
            th = X[2, i]
            nxt = X[:, i] + DT * ca.vertcat(ca.cos(th) * U[0, i], ca.sin(th) * U[0, i], U[1, i])
            if residual is not None:
                z = ca.vertcat(vm, U[:, i], up)
                y = residual.casadi_mean(z)
                nxt = nxt + DT * ca.vertcat(ca.cos(th) * y[0] - ca.sin(th) * y[1],
                                            ca.sin(th) * y[0] + ca.cos(th) * y[1], y[2])
            opti.subject_to(X[:, i + 1] == nxt)
            opti.subject_to(ca.mtimes(ca.DM(G1), U[:, i]) <= ca.DM(h1))
            # achieved velocity over step i (body frame at theta_i)
            d = X[:, i + 1] - X[:, i]
            vm = ca.vertcat((ca.cos(th) * d[0] + ca.sin(th) * d[1]) / DT, d[2] / DT)
            du = U[:, i] - up
            cost += cfg.r_v * (U[0, i] - p_ur[0, i]) ** 2 + cfg.r_w * (U[1, i] - p_ur[1, i]) ** 2
            cost += cfg.rd_v * du[0] ** 2 + cfg.rd_w * du[1] ** 2
            up = U[:, i]
            w = cfg.qf_scale if i == H - 1 else 1.0
            e = X[:, i + 1] - p_xr[:, i + 1]
            eth = ca.atan2(ca.sin(e[2]), ca.cos(e[2]))
            cost += w * (cfg.q_pos * (e[0] ** 2 + e[1] ** 2) + cfg.q_th * eth ** 2)
        opti.minimize(cost)
        opti.solver("ipopt", {"print_time": False, "ipopt.print_level": 0, "ipopt.sb": "yes",
                              "ipopt.max_iter": 60, "ipopt.warm_start_init_point": "yes"})
        self.opti, self.X, self.U = opti, X, U
        self.p = (p_x0, p_up, p_vm, p_xr, p_ur)
        self._Xw = None

    def reset(self):
        self._Xw = None

    def solve(self, x0, u_prev, v_meas0, x_ref, u_ref, U_warm):
        ca, opti = self.ca, self.opti
        p_x0, p_up, p_vm, p_xr, p_ur = self.p
        opti.set_value(p_x0, x0)
        opti.set_value(p_up, u_prev)
        opti.set_value(p_vm, v_meas0)
        # unwrap reference heading near the robot heading so the cost is smooth
        xr = np.array(x_ref, float)
        xr[:, 2] = x0[2] + np.unwrap(np.concatenate([[0.0], wrap_angle(xr[:, 2] - x0[2])]))[1:]
        opti.set_value(p_xr, xr.T)
        opti.set_value(p_ur, np.asarray(u_ref).T)
        opti.set_initial(self.U, np.asarray(U_warm).T)
        Xw = rollout(x0, U_warm, u_prev, v_meas0, None)[0]
        Xw[:, 2] = x0[2] + np.unwrap(Xw[:, 2] - x0[2])
        opti.set_initial(self.X, Xw.T)
        try:
            sol = opti.solve()
            U = np.array(sol.value(self.U)).T.reshape(-1, 2)
            X = np.array(sol.value(self.X)).T.reshape(-1, 3)
            return _project_mpc_plan(U, self.forward_speed_max), X, True
        except RuntimeError:
            U = np.array(opti.debug.value(self.U)).T.reshape(-1, 2)
            U = _project_mpc_plan(U, self.forward_speed_max)
            return U, rollout(x0, U, u_prev, v_meas0, None)[0], False
