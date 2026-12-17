"""Experiment loops shared by the local sim and the Robotarium uploads.

Both loops follow the same logging contract (one .npy per array, saved to the
working directory like project 3b, plus config.npy and printed progress):

  poses     (T,3,N)  pose measured at step k (before the command)
  cmd_raw   (T,2,N)  what our controller asked for
  cmd       (T,2,N)  after the safety barrier + rps wheel thresholding (what was sent)
  encoders  (T,2,N)
  mode      (T,N)    int code, see MODES / EXC_MODES
  t_wall    (T,)     wall-clock time of each step (checks the real loop period)
  config    ()       JSON string with every setting and seed

Tracking runs additionally log ref_x (T,3,N), ref_u (T,2,N), transient (T,N),
solve_ms (T,N) and solve_ok (T,N).
"""
import json
import os
import time

import numpy as np

from rmpc.dynamics import DT, project_to_limits, rps_threshold
from rmpc.features import measured_velocity
from rmpc.kanayama import go_to_point, kanayama
from rmpc.mpc import MPC, MPCConfig, rollout
from rmpc.references import SLOT_CENTERS, make_reference
from rmpc.robotarium_compat import finish, make_robotarium, make_uni_barrier

MODES = {"stopped": -1, "kanayama": 0, "nominal": 1, "gp": 2, "nn": 3}
EXC_MODES = {"steps": 0, "sine": 1, "random": 2, "leash": 3}


class RunLogger:
    def __init__(self, n_steps, n_robots, extra=None):
        T, N = n_steps, n_robots
        self.arrays = {
            "poses": np.full((T, 3, N), np.nan),
            "cmd_raw": np.full((T, 2, N), np.nan),
            "cmd": np.full((T, 2, N), np.nan),
            "encoders": np.zeros((T, 2, N)),
            "mode": np.full((T, N), -1, dtype=int),
            "t_wall": np.full(T, np.nan),
        }
        for name, (shape, fill, dtype) in (extra or {}).items():
            self.arrays[name] = np.full((T,) + shape, fill, dtype=dtype)

    def save(self, out_dir, config, n_steps_done):
        os.makedirs(out_dir, exist_ok=True)
        for name, arr in self.arrays.items():
            np.save(os.path.join(out_dir, name), arr[:n_steps_done])
        np.save(os.path.join(out_dir, "config"), np.array(json.dumps(config)))
        return sorted(self.arrays) + ["config"]


def _print_config(title, cfg):
    print(f"= {title} =")
    print("CONFIG_JSON " + json.dumps(cfg))


def _apply_barrier(r, barrier, cmd_raw, poses, use_barrier, wheel_speed_margin=0.0):
    cmd = barrier(cmd_raw.copy(), poses) if use_barrier else cmd_raw.copy()
    cmd = rps_threshold(cmd.T, wheel_speed_margin).T
    r.set_velocities(np.arange(cmd.shape[1]), cmd)
    return cmd


# ===================================================================== excitation

class ExcitationGenerator:
    """Per-robot command generator cycling through step / sine-sweep / random
    blocks, with a 'leash' that drives the robot back toward its slot centre
    when it leaves an ellipse. Leash steps are still valid training data."""

    def __init__(self, center, seed, block_s=(6.0, 10.0), leash=(0.32, 0.65), inner=0.12):
        self.c = np.asarray(center, float)
        self.rng = np.random.default_rng(seed)
        self.block_s = block_s
        self.leash = leash
        self.inner = inner
        self.kind_cycle = ["steps", "sine", "random"]
        self.kind_i = int(self.rng.integers(3))
        self.on_leash = False
        self._new_block()

    def _new_block(self):
        self.kind = self.kind_cycle[self.kind_i % 3]
        self.kind_i += 1
        self.left = int(self.rng.uniform(*self.block_s) / DT)
        self.t = 0
        self.hold = 0
        self.u = np.zeros(2)
        if self.kind == "sine":
            self.v0 = self.rng.uniform(0.06, 0.13)
            self.av = self.rng.uniform(0.02, 0.06)
            self.aw = self.rng.uniform(0.4, 1.8)
            self.f_v = self.rng.uniform(0.1, 0.4)
            self.f0, self.f1 = 0.1, self.rng.uniform(0.8, 2.0)  # chirp range for w (Hz)

    def _sample_u(self):
        v = self.rng.uniform(0.0, 0.19)
        w = self.rng.uniform(-1.6, 1.6)
        r = self.rng.random()
        if r < 0.1:
            v, w = 0.0, 0.0                      # stop (deadband / stiction)
        elif r < 0.2:
            v = 0.0                              # turn in place
        elif r < 0.3:
            w = 0.0                              # straight
        return project_to_limits([v, w])[0]

    def step(self, x):
        d = x[:2] - self.c
        outside = (d[0] / self.leash[0]) ** 2 + (d[1] / self.leash[1]) ** 2 > 1.0
        if outside:
            self.on_leash = True
        if self.on_leash:
            if np.hypot(*d) < self.inner:
                self.on_leash = False
                self._new_block()
            else:
                return go_to_point(x, self.c, v_nom=self.rng.uniform(0.08, 0.16)), EXC_MODES["leash"]
        if self.left <= 0:
            self._new_block()
        self.left -= 1
        self.t += 1
        t = self.t * DT
        if self.kind == "steps":
            if self.hold <= 0:
                self.u = self._sample_u()
                self.hold = int(self.rng.uniform(0.6, 1.6) / DT)
            self.hold -= 1
            u = self.u
        elif self.kind == "random":
            if self.hold <= 0:
                self.u = self._sample_u()
                self.hold = int(self.rng.uniform(0.1, 0.5) / DT)
            self.hold -= 1
            u = self.u
        else:  # chirp in w, slow sine in v
            T = self.block_s[1]
            phase = 2 * np.pi * (self.f0 * t + 0.5 * (self.f1 - self.f0) / T * t * t)
            u = project_to_limits([self.v0 + self.av * np.sin(2 * np.pi * self.f_v * t),
                                   self.aw * np.sin(phase)])[0]
        return u, EXC_MODES[self.kind]


def run_excitation(cfg, robotarium_cls=None, out_dir="."):
    """cfg keys: n_robots, duration_s, seed, use_barrier, local_sim."""
    seed = cfg.get("seed")
    if seed is None:
        seed = int(np.random.default_rng().integers(0, 2 ** 31))
    cfg = dict(cfg, seed=seed, dt=DT, script="excitation")
    N = cfg["n_robots"]
    T = int(cfg["duration_s"] / DT)
    rng = np.random.default_rng(seed)
    centers = SLOT_CENTERS[:N]
    init = np.array([[c[0], c[1], rng.uniform(-np.pi, np.pi)] for c in centers]).T
    cfg["initial_poses"] = init.tolist()
    _print_config("Excitation experiment", cfg)

    gens = [ExcitationGenerator(c, seed + 1000 * i) for i, c in enumerate(centers)]
    r = make_robotarium(N, init.copy(), cfg["local_sim"], robotarium_cls)
    barrier = make_uni_barrier()
    log = RunLogger(T, N)
    A = log.arrays
    t0 = time.time()
    k = 0
    try:
        for k in range(T):
            poses = r.get_poses()
            A["t_wall"][k] = time.time()
            A["poses"][k] = poses
            A["encoders"][k] = r.get_encoders()
            raw = np.zeros((2, N))
            for i in range(N):
                raw[:, i], A["mode"][k, i] = gens[i].step(poses[:, i])
            A["cmd_raw"][k] = raw
            A["cmd"][k] = _apply_barrier(r, barrier, raw, poses, cfg["use_barrier"])
            r.step()
            if k % 500 == 0:
                print(f"[step {k:5d}/{T}] elapsed={time.time() - t0:.1f}s")
        k = T
    finally:
        saved = log.save(out_dir, cfg, k)
        print(f"\n= EXPERIMENT COMPLETE =\nsteps={k} wall={time.time() - t0:.1f}s saved={saved}")
    finish(r)
    return out_dir


# ===================================================================== tracking

def _tracking_velocity_with_repeated_poses(pose_log, step, previous_velocity):
    """Estimate body velocity across fresh frames when a shared pose repeats."""
    if step == 0:
        return previous_velocity
    current, previous = pose_log[step], pose_log[step - 1]
    previous_repeated = step >= 2 and np.array_equal(previous, pose_log[step - 2])
    if np.array_equal(current, previous):
        return np.zeros_like(previous_velocity) if previous_repeated else previous_velocity
    span = 2 if previous_repeated else 1
    return measured_velocity(pose_log[step - span].T, current.T, dt=span * DT)


def run_tracking(cfg, models=None, robotarium_cls=None, out_dir="."):
    """Track per-robot references, switching controller per segment.

    cfg keys:
      robots: slot, path kind, and speed label or m/s for each robot;
              optional speed_profile lists [time_s, speed_m_s] knots
      schedule: list of controller names, e.g. ["nominal", "gp", "nn", "nominal"]
      laps_per_segment or segment_s (fixed duration across robots; needed for speed profiles),
      warmup_s, warmup_controller, settle_s, horizon, backend, use_barrier, local_sim,
      mpc (optional dict of MPCConfig overrides, e.g. {"q_pos": 500, "n_iter": 2})
      delay_steps (optional fixed command delay inside the total horizon)
      compact_log (optional, saves only the arrays needed by eval_tracking.py)
      filter_repeated_poses (optional, correct pose-derived velocities for repeated frames)
      wheel_speed_margin (optional m/s margin at final wheel saturation)
    models: {"gp": GPResidual, "nn": NNResidual}; controllers needing a missing
            model are skipped (logged as such).
    """
    models = models or {}
    delay_steps = cfg.get("delay_steps", 0)
    horizon = cfg.get("horizon", 15)
    compact = cfg.get("compact_log", False)
    filter_repeated_poses = cfg.get("filter_repeated_poses", False)
    if not 0 <= delay_steps < horizon:
        raise ValueError("delay_steps must be nonnegative and smaller than the horizon")
    for name, model in models.items():
        if getattr(model, "delay_steps", 0) != delay_steps:
            raise ValueError(f"{name} model and controller use different command delays")
    history_offset = max((getattr(model, "command_history", 1) - 1
                          for model in models.values()), default=0)
    N = len(cfg["robots"])
    refs = [make_reference(rc["kind"], rc["slot"], rc["speed"], rc.get("speed_profile"))
            for rc in cfg["robots"]]
    schedule = [c for c in cfg["schedule"] if c in ("kanayama", "nominal") or c in models]
    skipped = [c for c in cfg["schedule"] if c not in schedule]
    warm = int(cfg.get("warmup_s", 10.0) / DT)
    warm_ctrl = cfg.get("warmup_controller", "nominal")
    settle = int(cfg.get("settle_s", 2.0) / DT)
    if "segment_s" in cfg:
        segment_s = cfg["segment_s"]
        if not np.isfinite(segment_s) or segment_s <= 0:
            raise ValueError("segment_s must be positive and finite")
        seg_len = [int(np.ceil(segment_s / DT))] * N
    else:
        if any("speed_profile" in rc for rc in cfg["robots"]):
            raise ValueError("speed profiles require a fixed segment_s")
        seg_len = [int(cfg["laps_per_segment"] * ref.steps_per_lap()) for ref in refs]
    T = warm + max(seg_len) * len(schedule)
    if delay_steps:
        T += delay_steps + 1  # End with zero requests and drain the queue.
    cfg = dict(cfg, dt=DT, script="tracking", schedule_run=schedule, skipped=skipped,
               ref_names=[ref.name for ref in refs], seg_len=seg_len, n_steps=T,
               est_duration_s=round(T * DT, 1))
    if delay_steps:
        cfg["optimized_horizon"] = horizon - delay_steps
    _print_config("Tracking experiment", cfg)
    if skipped:
        print(f"WARNING: no model for {skipped}; skipped")

    wheel_speed_margin = cfg.get("wheel_speed_margin", 0.0)
    mcfg = MPCConfig(**dict(cfg.get("mpc", {}), horizon=horizon - delay_steps))
    backend = cfg.get("backend", "sqp")
    ctrls = []
    for i in range(N):
        d = {"nominal": MPC(mcfg, None, backend)}
        for name in ("gp", "nn"):
            if name in models:
                d[name] = MPC(mcfg, models[name], backend)
        ctrls.append(d)

    init = np.stack([ref.at(0)[0][0] for ref in refs], axis=1)
    r = make_robotarium(N, init.copy(), cfg["local_sim"], robotarium_cls)
    barrier = make_uni_barrier()
    log = RunLogger(T, N, extra={
        "ref_x": ((3, N), np.nan, float), "ref_u": ((2, N), np.nan, float),
        "transient": ((N,), True, bool), "solve_ms": ((N,), np.nan, float),
        "solve_ok": ((N,), True, bool)})
    if compact:
        del log.arrays["encoders"], log.arrays["ref_u"]
    A = log.arrays
    # At step k, history[q] was effective at k-1. The following
    # delay_steps commands have already been sent and will take effect next.
    history = np.zeros((T + delay_steps + 1 + history_offset, 2, N))
    u_prev = np.zeros((2, N))
    x_prev = None
    pose_velocity = np.zeros((N, 2))
    active = [None] * N
    t0 = time.time()
    k = 0
    try:
        for k in range(T):
            poses = r.get_poses()
            A["t_wall"][k] = time.time()
            A["poses"][k] = poses
            if filter_repeated_poses:
                pose_velocity = _tracking_velocity_with_repeated_poses(A["poses"], k, pose_velocity)
            elif x_prev is not None:
                pose_velocity = measured_velocity(x_prev.T, poses.T)
            if not compact:
                A["encoders"][k] = r.get_encoders()
            raw = np.zeros((2, N))
            q = k + history_offset
            for i in range(N):
                x = poses[:, i]
                if k < warm:
                    name, transient = warm_ctrl, True
                else:
                    seg = (k - warm) // seg_len[i]
                    if seg >= len(schedule):
                        name, transient = "stopped", True
                    else:
                        name = schedule[seg]
                        transient = (k - warm) % seg_len[i] < settle
                if name != active[i]:
                    for c in ctrls[i].values():
                        c.reset()
                    active[i] = name
                A["mode"][k, i] = MODES[name]
                A["transient"][k, i] = transient
                if name == "stopped":
                    continue
                xr, ur = refs[i].window(k, horizon)
                A["ref_x"][k, :, i] = xr[0]
                if not compact:
                    A["ref_u"][k, :, i] = ur[0]
                if name == "kanayama":
                    raw[:, i] = kanayama(x, xr[0], ur[0])
                    continue
                vm = pose_velocity[i]
                controller = ctrls[i][name]
                count = getattr(controller.residual, "command_history", 1)
                past = history[q - np.arange(count), :, i] if count > 1 else None
                prefix_ms = 0.0
                if delay_steps:
                    t_prefix = time.perf_counter()
                    pending = history[q + 1:q + delay_steps + 1, :, i]
                    prefix, _, _ = rollout(x, pending, history[q, :, i], vm,
                                            controller.residual, u_history=past)
                    vm = measured_velocity(prefix[-2], prefix[-1])
                    x = prefix[-1]
                    if past is not None:
                        past = np.vstack((pending[::-1], past))[:count]
                    prefix_ms = 1e3 * (time.perf_counter() - t_prefix)
                u, info = controller(x, u_prev[:, i], vm, xr[delay_steps:], ur[delay_steps:],
                                     u_history=past)
                if delay_steps and (not info["ok"] or not np.all(np.isfinite(u))):
                    u, info["ok"] = np.zeros(2), False
                    controller.reset()
                elif not np.all(np.isfinite(u)):
                    u, info["ok"] = kanayama(x, xr[0], ur[0]), False
                    if mcfg.forward_speed_max is not None:
                        u[0] = np.clip(u[0], 0.0, mcfg.forward_speed_max)
                raw[:, i] = u
                A["solve_ms"][k, i] = info["solve_ms"] + prefix_ms
                A["solve_ok"][k, i] = info["ok"]
            A["cmd_raw"][k] = raw
            cmd = _apply_barrier(r, barrier, raw, poses, cfg["use_barrier"], wheel_speed_margin)
            A["cmd"][k] = cmd
            history[q + delay_steps + 1] = cmd
            u_prev = cmd
            x_prev = poses
            r.step()
            if k % 500 == 0:
                ms = A["solve_ms"][max(0, k - 500):k + 1]
                ms_txt = f"{np.nanmean(ms):.1f}" if np.any(np.isfinite(ms)) else "-"
                print(f"[step {k:5d}/{T}] modes={[active[i] for i in range(N)]} "
                      f"solve_ms(avg)={ms_txt} elapsed={time.time() - t0:.1f}s")
        k = T
    finally:
        saved = log.save(out_dir, cfg, k)
        print(f"\n= EXPERIMENT COMPLETE =\nsteps={k} wall={time.time() - t0:.1f}s saved={saved}")
    finish(r)
    return out_dir
