"""Load logged runs and turn them into residual-learning datasets.

A run directory holds the .npy files written by rmpc.runners (see its
docstring). Real Robotarium downloads go in data/real/<YYYYMMDD>_<type>_<id>/,
local sim runs in data/sim/....
"""
import glob
import json
import os

import numpy as np

from rmpc.dynamics import DT
from rmpc.features import make_history_features, measured_velocity, residual_target


def find_runs(patterns):
    """Expand globs to run directories (those containing poses.npy)."""
    if isinstance(patterns, str):
        patterns = [patterns]
    out = []
    for p in patterns:
        for d in sorted(glob.glob(p)):
            if os.path.isfile(os.path.join(d, "poses.npy")):
                out.append(d)
    return out


def load_run(run_dir):
    run = {"dir": run_dir, "name": os.path.basename(os.path.normpath(run_dir))}
    for f in sorted(os.listdir(run_dir)):
        if f.endswith(".npy"):
            run[f[:-4]] = np.load(os.path.join(run_dir, f))
    run["config"] = json.loads(str(run["config"])) if "config" in run else {}
    return run


def valid_step_mask(run, barrier_tol=1e-4, dt_tol=0.5):
    """(T,N) bool: step k can be used as a (x_k, u_k) -> x_{k+1} sample."""
    P, C, Craw = run["poses"], run["cmd"], run["cmd_raw"]
    T, _, N = P.shape
    ok = np.zeros((T, N), dtype=bool)
    if T < 3:
        return ok
    finite = np.isfinite(P).all(1) & np.isfinite(C).all(1)
    untouched = np.abs(C - Craw).max(1) < barrier_tol          # barrier/threshold inactive
    k = np.arange(1, T - 1)
    ok[k] = (finite[k - 1] & finite[k] & finite[k + 1] & untouched[k] & untouched[k - 1])
    # real loop timing: drop steps whose period is far from DT
    if not run["config"].get("local_sim", True) and "t_wall" in run:
        dt = np.diff(run["t_wall"])
        good = np.abs(dt - DT) < dt_tol * DT
        ok[k] &= (good[k - 1] & good[k])[:, None]
    return ok


def build_dataset(runs, barrier_tol=1e-4, dt_tol=0.5, delay_steps=0, command_history=1):
    """Stack all valid samples from runs.

    Each row contains achieved velocity, the command effective now, and
    command_history previous effective commands, in newest-first order.
    Returns Z, Y (n,3), and a dict with run index, robot, step, and mode arrays.
    """
    if delay_steps < 0 or command_history < 1:
        raise ValueError("delay_steps must be nonnegative and command_history must be positive")
    Zs, Ys, meta = [], [], {"run": [], "robot": [], "step": [], "mode": []}
    for ri, run in enumerate(runs):
        P, C = run["poses"], run["cmd"]
        span = delay_steps + command_history
        if len(P) <= span + 1:
            continue
        steps = np.arange(span, len(P) - 1)
        if span == 1:
            valid = valid_step_mask(run, barrier_tol, dt_tol)[steps]
        else:
            command_indices = steps[:, None] - delay_steps - np.arange(command_history + 1)
            commands = C[command_indices]
            raw = run["cmd_raw"][command_indices]
            valid = (np.abs(commands - raw) < barrier_tol).all(axis=(1, 2))
            if not run["config"].get("local_sim", True) and "t_wall" in run:
                dt = np.diff(run["t_wall"])
                good = np.abs(dt - DT) < dt_tol * DT
                valid &= np.lib.stride_tricks.sliding_window_view(good, span + 1).all(axis=1)[:, None]
        for i in range(P.shape[2]):
            ks = steps[valid[:, i]]
            if len(ks) == 0:
                continue
            x_prev, x, x_next = P[ks - 1, :, i], P[ks, :, i], P[ks + 1, :, i]
            history = C[ks[:, None] - delay_steps - np.arange(command_history + 1), :, i]
            z = make_history_features(measured_velocity(x_prev, x), history)
            y = residual_target(x, history[:, 0], x_next)
            finite = np.isfinite(z).all(1) & np.isfinite(y).all(1)
            ks = ks[finite]
            if len(ks) == 0:
                continue
            Zs.append(z[finite])
            Ys.append(y[finite])
            meta["run"].append(np.full(len(ks), ri))
            meta["robot"].append(np.full(len(ks), i))
            meta["step"].append(ks)
            meta["mode"].append(run["mode"][ks, i] if "mode" in run else np.zeros(len(ks), int))
    if not Zs:
        raise ValueError("no valid samples in the given runs")
    meta = {k: np.concatenate(v) for k, v in meta.items()}
    Z, Y = np.vstack(Zs), np.vstack(Ys)
    if span > 1:
        order = np.lexsort((meta["robot"], meta["step"], meta["run"]))
        Z, Y = Z[order], Y[order]
        meta = {key: values[order] for key, values in meta.items()}
    return Z, Y, meta


def split_by_run(meta, val_runs):
    """Boolean train/val masks; val_runs is a list of run indices held out."""
    val = np.isin(meta["run"], list(val_runs))
    return ~val, val
