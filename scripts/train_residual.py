"""Train the GP and NN residual models from logged runs.

  python scripts/train_residual.py --runs "data/real/*excitation*" --out models
  python scripts/train_residual.py --runs "data/sim/exc_*" --val-runs "data/sim/exc_2*"

Validation is always on held-out RUNS (never random steps: neighbouring steps
are nearly identical, so a random split would overstate accuracy). By default
the last run is held out; models are then refit on all runs before saving.
Writes models/gp.npz, models/nn.npz and models/train_report.json.
"""
import argparse
import json
import os
import time

import numpy as np

from rmpc.data import build_dataset, find_runs, load_run, split_by_run
from rmpc.features import TARGET_NAMES
from rmpc.residual import GPResidual, NNResidual


def scores(Y, pred):
    err = Y - pred
    rmse = np.sqrt((err ** 2).mean(0))
    r2 = 1 - (err ** 2).sum(0) / np.maximum(((Y - Y.mean(0)) ** 2).sum(0), 1e-12)
    return rmse, r2


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="globs of run directories")
    ap.add_argument("--val-runs", nargs="*", default=None, help="globs held out for validation")
    ap.add_argument("--out", default="models")
    ap.add_argument("--models", nargs="+", default=["gp", "nn"], choices=["gp", "nn"])
    ap.add_argument("--gp-points", type=int, default=600, help="GP inducing points")
    ap.add_argument("--gp-variance", action="store_true", help="also store K^-1 for GP variance (large)")
    ap.add_argument("--nn-hidden", type=int, nargs="+", default=[32, 32])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--delay-steps", type=int, default=0,
                    help="steps between sending a command and its effect")
    ap.add_argument("--command-history", type=int, default=1,
                    help="number of previous effective commands in each residual input")
    ap.add_argument("--no-refit", action="store_true", help="save the models fit on the train split only")
    a = ap.parse_args(argv)

    dirs = find_runs(a.runs)
    val_dirs = set(find_runs(a.val_runs)) if a.val_runs else set()
    dirs = sorted(set(dirs) | val_dirs)
    if not dirs:
        raise SystemExit(f"no runs match {a.runs}")
    runs = [load_run(d) for d in dirs]
    if a.delay_steps < 0 or a.command_history < 1:
        ap.error("--delay-steps must be nonnegative and --command-history must be positive")
    dt_tol = 0.25 if a.delay_steps or a.command_history > 1 else 0.5
    Z, Y, meta = build_dataset(runs, dt_tol=dt_tol, delay_steps=a.delay_steps,
                               command_history=a.command_history)
    val_idx = [i for i, d in enumerate(dirs) if d in val_dirs] or ([len(dirs) - 1] if len(dirs) > 1 else [])
    tr, va = split_by_run(meta, val_idx)
    if not va.any():
        print("only one run: validating on the last 20% of its steps instead")
        cut = np.quantile(meta["step"], 0.8)
        va = meta["step"] >= cut
        tr = ~va

    print(f"runs: {len(dirs)} ({len(val_idx)} held out)  samples: train={tr.sum()} val={va.sum()}")
    print(f"delay={a.delay_steps} steps, previous effective commands={a.command_history}, inputs={Z.shape[1]}")
    print("target std (m/s, m/s, rad/s):", np.round(Y.std(0), 5))
    report = dict(runs=dirs, val_runs=[dirs[i] for i in val_idx], n_train=int(tr.sum()), n_val=int(va.sum()),
                  targets=TARGET_NAMES, delay_steps=a.delay_steps, command_history=a.command_history,
                  created=time.strftime("%Y-%m-%d %H:%M"), models={})

    rmse0, _ = scores(Y[va], np.zeros_like(Y[va]))
    print(f"{'nominal (r=0)':14s} val RMSE {np.round(rmse0, 5)}")
    report["models"]["nominal"] = dict(val_rmse=rmse0.tolist())

    os.makedirs(a.out, exist_ok=True)
    for name in a.models:
        t0 = time.time()
        if name == "gp":
            fit = lambda Zf, Yf: GPResidual.fit(Zf, Yf, max_points=a.gp_points, seed=a.seed,
                                                       keep_variance=a.gp_variance)  # noqa: E731
        else:
            fit = lambda Zf, Yf: NNResidual.fit(Zf, Yf, hidden=tuple(a.nn_hidden), seed=a.seed)  # noqa: E731
        model = fit(Z[tr], Y[tr])
        rmse, r2 = scores(Y[va], model.mean(Z[va]))
        print(f"{name:14s} val RMSE {np.round(rmse, 5)}  R2 {np.round(r2, 3)}  "
              f"(RMSE vs nominal: {np.round(100 * (1 - rmse / rmse0), 1)}% lower)  fit {time.time() - t0:.1f}s")
        if not a.no_refit:
            model = fit(Z, Y)
        model.delay_steps = a.delay_steps
        model.command_history = a.command_history
        path = os.path.join(a.out, f"{name}.npz")
        model.save(path)
        report["models"][name] = dict(val_rmse=rmse.tolist(), val_r2=r2.tolist(), path=path,
                                      refit_on_all=not a.no_refit)
        print(f"  saved {path} ({os.path.getsize(path) / 1024:.0f} KB)")
    with open(os.path.join(a.out, "train_report.json"), "w") as fh:
        json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main()
