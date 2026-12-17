"""Figures for the report (matplotlib, Agg backend safe)."""
import numpy as np

from rmpc.dynamics import ARENA_X, ARENA_Y
from rmpc.metrics import MODE_NAMES

COLORS = {"kanayama": "#9e9e9e", "nominal": "#1f5fbf", "gp": "#d9711c", "nn": "#2e9e5b", "stopped": "#cccccc"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_tracking_run(run, path):
    """Arena view (path per controller) + position error vs time, one row per robot."""
    plt = _plt()
    P, R, M = run["poses"], run["ref_x"], run["mode"]
    N = P.shape[2]
    t = np.arange(P.shape[0]) * run["config"].get("dt", 0.033)
    fig, axes = plt.subplots(N, 2, figsize=(11, 3.2 * N), squeeze=False,
                             gridspec_kw={"width_ratios": [1, 2]})
    for i in range(N):
        ax, ax2 = axes[i]
        ax.plot(R[:, 0, i], R[:, 1, i], color="k", lw=0.8, ls="--", label="reference")
        err = 1e3 * np.hypot(P[:, 0, i] - R[:, 0, i], P[:, 1, i] - R[:, 1, i])
        for code in np.unique(M[:, i]):
            name = MODE_NAMES.get(int(code), str(code))
            if name == "stopped":
                continue
            m = M[:, i] == code
            ax.plot(np.where(m, P[:, 0, i], np.nan), np.where(m, P[:, 1, i], np.nan),
                    color=COLORS.get(name), lw=1.0, label=name)
            ax2.plot(t, np.where(m, err, np.nan), color=COLORS.get(name), lw=0.9, label=name)
        tr = run["transient"][:, i]
        ax2.fill_between(t, 0, 1, where=tr, transform=ax2.get_xaxis_transform(), color="0.9", lw=0)
        ax.set_aspect("equal")
        b = (np.nanmin(R[:, 0, i]), np.nanmax(R[:, 0, i]), np.nanmin(R[:, 1, i]), np.nanmax(R[:, 1, i]))
        ax.set_xlim(b[0] - 0.1, b[1] + 0.1)
        ax.set_ylim(b[2] - 0.1, b[3] + 0.1)
        rc = run["config"].get("robots", [{}] * N)[i]
        ax.set_title(f"robot {i}: {rc.get('kind', '')} {rc.get('speed', '')}", fontsize=10)
        ax2.set_ylabel("position error [mm]")
        ax2.set_xlabel("time [s]")
        ax2.legend(loc="upper right", fontsize=8, ncol=4)
        ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_excitation_run(run, path):
    plt = _plt()
    P, C = run["poses"], run["cmd"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    for i in range(P.shape[2]):
        a1.plot(P[:, 0, i], P[:, 1, i], lw=0.6)
        a2.scatter(C[:, 0, i], C[:, 1, i], s=1, alpha=0.3)
    a1.set_xlim(*ARENA_X)
    a1.set_ylim(*ARENA_Y)
    a1.set_aspect("equal")
    a1.set_title("excitation paths")
    a2.set_xlabel("v cmd [m/s]")
    a2.set_ylabel("w cmd [rad/s]")
    a2.set_title("command coverage")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_summary_bars(rows, path, metric="rms_pos_mm", ylabel="RMS position error [mm]"):
    """Grouped bars: one group per (path, speed), one bar per controller."""
    plt = _plt()
    groups = sorted({(r["path"], r["speed"]) for r in rows})
    ctrls = [c for c in ("kanayama", "nominal", "gp", "nn") if any(r["controller"] == c for r in rows)]
    fig, ax = plt.subplots(figsize=(1.8 + 1.6 * len(groups), 3.6))
    w = 0.8 / max(len(ctrls), 1)
    for j, c in enumerate(ctrls):
        vals = []
        for g in groups:
            v = [r[metric] for r in rows if (r["path"], r["speed"]) == g and r["controller"] == c]
            vals.append(np.mean(v) if v else np.nan)
        ax.bar(np.arange(len(groups)) + (j - (len(ctrls) - 1) / 2) * w, vals, w, label=c, color=COLORS.get(c))
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels([f"{p}\n{s}" for p, s in groups])
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
