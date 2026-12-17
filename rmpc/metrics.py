"""Evaluation metrics from the proposal.

* tracking: RMS position / heading error per robot and controller segment
* prediction: one-step and N-step open-loop prediction error (nominal vs learned)
* compute: MPC solve-time statistics
"""
import numpy as np

from rmpc.dynamics import wrap_angle
from rmpc.data import valid_step_mask
from rmpc.features import measured_velocity
from rmpc.mpc import rollout
from rmpc.runners import MODES

MODE_NAMES = {v: k for k, v in MODES.items()}


def tracking_table(run):
    """List of dict rows: one per (robot, controller) over non-transient steps."""
    P, R = run["poses"], run["ref_x"]
    cfg = run["config"]
    rows = []
    barrier_active = np.abs(run["cmd"] - run["cmd_raw"]).max(1) > 1e-4
    for i in range(P.shape[2]):
        for code in np.unique(run["mode"][:, i]):
            name = MODE_NAMES.get(int(code), str(code))
            if name == "stopped":
                continue
            m = (run["mode"][:, i] == code) & ~run["transient"][:, i] & np.isfinite(R[:, 0, i])
            if m.sum() < 10:
                continue
            e_xy = np.hypot(P[m, 0, i] - R[m, 0, i], P[m, 1, i] - R[m, 1, i])
            e_th = wrap_angle(P[m, 2, i] - R[m, 2, i])
            ms = run["solve_ms"][m, i]
            ms = ms[np.isfinite(ms)]
            rc = cfg.get("robots", [{}] * P.shape[2])[i]
            rows.append(dict(
                run=run["name"], robot=i, path=rc.get("kind", "?"), speed=rc.get("speed", "?"),
                controller=name, n=int(m.sum()),
                rms_pos_mm=1e3 * float(np.sqrt(np.mean(e_xy ** 2))),
                max_pos_mm=1e3 * float(e_xy.max()),
                rms_th_deg=float(np.degrees(np.sqrt(np.mean(e_th ** 2)))),
                solve_ms_mean=float(ms.mean()) if len(ms) else float("nan"),
                solve_ms_p95=float(np.percentile(ms, 95)) if len(ms) else float("nan"),
                solve_ok=float(run["solve_ok"][m, i].mean()),
                barrier_frac=float(barrier_active[m, i].mean()),
            ))
    return rows


def prediction_errors(run, models, horizons=(1, 15), stride=5):
    """Open-loop prediction error using logged commands.

    models: {"nominal": None, "gp": GPResidual, ...}
    Returns {name: {N: (pos_rmse_mm, heading_rmse_deg, n)}}.
    """
    P, C = run["poses"], run["cmd"]
    mask = valid_step_mask(run)
    T = P.shape[0]
    Nmax = max(horizons)
    out = {name: {N: [[], []] for N in horizons} for name in models}
    for i in range(P.shape[2]):
        # windows k..k+Nmax must be fully valid
        good = mask[:, i]
        csum = np.concatenate([[0], np.cumsum(good)])
        for k in range(1, T - Nmax - 1, stride):
            if csum[k + Nmax] - csum[k] < Nmax:
                continue
            x0 = P[k, :, i]
            vm = measured_velocity(P[k - 1, :, i], x0)
            U = C[k:k + Nmax, :, i]
            for name, model in models.items():
                X = rollout(x0, U, C[k - 1, :, i], vm, model)[0]
                for N in horizons:
                    true = P[k + N, :, i]
                    out[name][N][0].append(np.hypot(*(X[N, :2] - true[:2])))
                    out[name][N][1].append(wrap_angle(X[N, 2] - true[2]))
    res = {}
    for name in models:
        res[name] = {}
        for N in horizons:
            e, th = np.array(out[name][N][0]), np.array(out[name][N][1])
            if len(e) == 0:
                res[name][N] = (float("nan"), float("nan"), 0)
            else:
                res[name][N] = (1e3 * float(np.sqrt(np.mean(e ** 2))),
                                float(np.degrees(np.sqrt(np.mean(th ** 2)))), len(e))
    return res


def loop_period_stats(run):
    dt = np.diff(run["t_wall"])
    dt = dt[np.isfinite(dt)]
    if len(dt) == 0:
        return {}
    return dict(mean_ms=1e3 * dt.mean(), p95_ms=1e3 * np.percentile(dt, 95), max_ms=1e3 * dt.max())


def format_table(rows, cols, floatfmt="{:.2f}"):
    """Markdown table."""
    head = "| " + " | ".join(cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    lines = [head, sep]
    for r in rows:
        cells = [floatfmt.format(r[c]) if isinstance(r[c], float) else str(r[c]) for c in cols]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
