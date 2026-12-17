"""Tracking results table + figures from tracking runs.

  python scripts/eval_tracking.py --runs "data/real/*track*" --out report

Prints a markdown table (per robot x controller: RMS/max position error, RMS
heading error, solve time, barrier activity) and a summary of the residual
controllers' improvement over the nominal MPC on the same robot and path.
Writes <out>/tracking_table.md and <out>/figures/*.png.
"""
import argparse
import os

import numpy as np

from rmpc.data import find_runs, load_run
from rmpc.metrics import format_table, loop_period_stats, tracking_table
from rmpc.plotting import plot_summary_bars, plot_tracking_run

COLS = ["run", "robot", "path", "speed", "controller", "n", "rms_pos_mm", "max_pos_mm", "rms_th_deg",
        "solve_ms_mean", "solve_ms_p95", "solve_ok", "barrier_frac"]


def improvement_rows(rows):
    out = []
    keys = sorted({(r["run"], r["robot"]) for r in rows})
    for key in keys:
        rs = [r for r in rows if (r["run"], r["robot"]) == key]
        nom = [r["rms_pos_mm"] for r in rs if r["controller"] == "nominal"]
        if not nom:
            continue
        base = float(np.mean(nom))
        for r in rs:
            if r["controller"] in ("gp", "nn", "kanayama"):
                out.append(dict(run=key[0], robot=key[1], path=r["path"], speed=r["speed"],
                                controller=r["controller"], nominal_mm=base, this_mm=r["rms_pos_mm"],
                                change_pct=100.0 * (r["rms_pos_mm"] - base) / base))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="report")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)

    dirs = find_runs(a.runs)
    if not dirs:
        raise SystemExit(f"no runs match {a.runs}")
    rows = []
    fig_dir = os.path.join(a.out, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    for d in dirs:
        run = load_run(d)
        if "ref_x" not in run:
            print(f"skip {d}: not a tracking run")
            continue
        rows += tracking_table(run)
        lp = loop_period_stats(run)
        if lp and not run["config"].get("local_sim", True):
            print(f"{run['name']}: loop period mean {lp['mean_ms']:.1f} ms, p95 {lp['p95_ms']:.1f}, max {lp['max_ms']:.1f}")
        if not a.no_plots:
            plot_tracking_run(run, os.path.join(fig_dir, f"tracking_{run['name']}.png"))
    if not rows:
        raise SystemExit("no tracking rows")

    table = format_table(rows, COLS)
    imp = improvement_rows(rows)
    imp_table = format_table(imp, ["run", "robot", "path", "speed", "controller", "nominal_mm", "this_mm", "change_pct"],
                             floatfmt="{:.1f}") if imp else "(no nominal baseline segments)"
    print(table)
    print("\nChange in RMS position error vs nominal MPC (negative = better):")
    print(imp_table)
    with open(os.path.join(a.out, "tracking_table.md"), "w") as fh:
        fh.write("## Tracking results\n\n" + table + "\n\n## Change vs nominal MPC\n\n" + imp_table + "\n")
    if not a.no_plots:
        plot_summary_bars(rows, os.path.join(fig_dir, "tracking_summary_pos.png"))
        plot_summary_bars(rows, os.path.join(fig_dir, "tracking_summary_heading.png"), "rms_th_deg",
                          "RMS heading error [deg]")
    print(f"\nwrote {os.path.join(a.out, 'tracking_table.md')} and figures in {fig_dir}")


if __name__ == "__main__":
    main()
