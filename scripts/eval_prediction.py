"""One-step and multi-step prediction error: nominal model vs learned residuals.

  python scripts/eval_prediction.py --runs "data/real/*excitation*3" --models gp=models/gp.npz nn=models/nn.npz

Open-loop rollouts from logged states with logged commands. Evaluate on runs
that were NOT used for training (pass the held-out runs). Tracking runs work
too (all logged steps are used, regardless of controller).
"""
import argparse
import os

from rmpc.data import find_runs, load_run
from rmpc.metrics import format_table, prediction_errors
from rmpc.residual import load_residual


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--models", nargs="*", default=["gp=models/gp.npz", "nn=models/nn.npz"])
    ap.add_argument("--horizons", type=int, nargs="+", default=[1, 5, 15])
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--out", default="report")
    a = ap.parse_args(argv)

    models = {"nominal": None}
    for spec in a.models:
        name, path = spec.split("=", 1)
        if os.path.isfile(path):
            models[name] = load_residual(path)
        else:
            print(f"skip {name}: {path} not found")
    rows = []
    for d in find_runs(a.runs):
        run = load_run(d)
        res = prediction_errors(run, models, horizons=tuple(a.horizons), stride=a.stride)
        for name, per_n in res.items():
            for N, (pos, th, n) in per_n.items():
                rows.append(dict(run=run["name"], model=name, steps=N, horizon_s=round(N * 0.033, 2),
                                 pos_rmse_mm=pos, heading_rmse_deg=th, n=n))
    if not rows:
        raise SystemExit(f"no runs match {a.runs}")
    rows.sort(key=lambda r: (r["run"], r["steps"], r["model"]))
    table = format_table(rows, ["run", "steps", "horizon_s", "model", "pos_rmse_mm", "heading_rmse_deg", "n"],
                         floatfmt="{:.3f}")
    print(table)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "prediction_table.md"), "w") as fh:
        fh.write("## Open-loop prediction error\n\n" + table + "\n")


if __name__ == "__main__":
    main()
