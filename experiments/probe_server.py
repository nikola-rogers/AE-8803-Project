"""Robotarium server probe. Upload as-is (standalone, no rmpc imports).

Answers, in log.txt:
  1. Python / numpy / scipy / cvxopt versions; is casadi / sklearn / torch installed?
     -> decides the MPC backend (casadi NMPC vs numpy+cvxopt SQP)
  2. Which rps API the server has (barrier name, debug()).
  3. Are extra uploaded files visible next to the main file?
  4. How long a 30-variable QP (our MPC size) takes on the server CPU.
  5. The real control-loop period while driving one robot (t_wall.npy).

Local test:  python experiments/probe_server.py   (LOCAL_SIM = True)
Before uploading set LOCAL_SIM = False (or use bundle.py --real).
"""
import importlib
import os
import platform
import sys
import time

import numpy as np
import rps.robotarium as robotarium
from rps.utilities import barrier_certificates as bc

LOCAL_SIM = True
DURATION_S = 20.0

print("= PROBE =")
print("python", sys.version.replace("\n", " "))
print("platform", platform.platform(), "cpus", os.cpu_count())
for name in ["numpy", "scipy", "cvxopt", "casadi", "sklearn", "torch", "matplotlib", "quadprog", "osqp"]:
    try:
        mod = importlib.import_module(name)
        print(f"PKG {name} {getattr(mod, '__version__', 'installed')}")
    except Exception as exc:  # noqa: BLE001 - report anything
        print(f"PKG {name} MISSING ({type(exc).__name__})")
print("RPS barrier names:", [n for n in dir(bc) if "barrier" in n])
print("RPS Robotarium has debug():", hasattr(robotarium.Robotarium, "debug"))
print("CWD", os.getcwd())
print("FILES", sorted(os.listdir(".")))

# --- QP timing (same size as the MPC: 30 vars, 150 constraints)
try:
    import cvxopt
    cvxopt.solvers.options["show_progress"] = False
    rng = np.random.default_rng(0)
    M = rng.normal(size=(30, 30))
    P = cvxopt.matrix(M @ M.T + 30 * np.eye(30))
    q = cvxopt.matrix(rng.normal(size=30))
    G = cvxopt.matrix(np.vstack([np.eye(30), -np.eye(30), rng.normal(size=(90, 30))]))
    h = cvxopt.matrix(np.ones(150))
    t0 = time.perf_counter()
    for _ in range(50):
        cvxopt.solvers.qp(P, q, G, h)
    print(f"TIMING cvxopt_qp30 {1e3 * (time.perf_counter() - t0) / 50:.2f} ms")
except Exception as exc:  # noqa: BLE001
    print("TIMING cvxopt FAILED", repr(exc))

try:
    import casadi as ca
    opti = ca.Opti()
    U = opti.variable(2, 15)
    X = opti.variable(3, 16)
    opti.subject_to(X[:, 0] == 0)
    for i in range(15):
        th = X[2, i]
        opti.subject_to(X[:, i + 1] == X[:, i] + 0.033 * ca.vertcat(ca.cos(th) * U[0, i], ca.sin(th) * U[0, i], U[1, i]))
    opti.subject_to(opti.bounded(-0.2, U[0, :], 0.2))
    opti.minimize(ca.sumsqr(X[0, :] - 0.1) + ca.sumsqr(X[1, :] - 0.05) + 1e-2 * ca.sumsqr(U))
    opti.solver("ipopt", {"print_time": False, "ipopt.print_level": 0, "ipopt.sb": "yes"})
    t0 = time.perf_counter()
    for _ in range(10):
        opti.solve()
    print(f"TIMING casadi_ipopt_H15 {1e3 * (time.perf_counter() - t0) / 10:.2f} ms")
except Exception as exc:  # noqa: BLE001
    print("TIMING casadi FAILED", repr(exc))

# --- drive one robot gently, measure the real loop period
make_barrier = getattr(bc, "create_uni_barrier_certificate_with_boundary", None) or \
    getattr(bc, "create_unicycle_barrier_certificate_with_boundary")
init = np.array([[0.0], [0.0], [0.0]])
r = robotarium.Robotarium(number_of_robots=1, show_figure=not LOCAL_SIM,
                          sim_in_real_time=not LOCAL_SIM, initial_conditions=init.copy())
barrier = make_barrier()
T = int(DURATION_S / 0.033)
t_wall = np.zeros(T)
poses = np.zeros((T, 3, 1))
cmds = np.zeros((T, 2, 1))
for k in range(T):
    p = r.get_poses()
    t_wall[k] = time.time()
    poses[k] = p
    phase = (k // 90) % 4                      # 3 s blocks: forward, spin, forward-turn, stop
    u = [[0.10, 0.0], [0.0, 1.5], [0.08, 0.8], [0.0, 0.0]][phase]
    dxu = barrier(np.array(u, float).reshape(2, 1), p)
    cmds[k] = dxu
    r.set_velocities(np.arange(1), dxu)
    r.step()
np.save("t_wall", t_wall)
np.save("poses", poses)
np.save("cmd", cmds)
dt = np.diff(t_wall)
print(f"LOOP dt mean={1e3 * dt.mean():.2f} ms p95={1e3 * np.percentile(dt, 95):.2f} ms max={1e3 * dt.max():.2f} ms")
print("= PROBE COMPLETE =")
if hasattr(r, "debug"):
    r.debug()
else:
    r.call_at_scripts_end()
