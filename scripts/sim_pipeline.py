"""End-to-end dry run of the whole project in the perturbed simulator.

  python scripts/sim_pipeline.py            # ~6 min
  python scripts/sim_pipeline.py --quick    # ~1.5 min smoke test

Runs exactly the entry points used with real data:
  1. experiments/excitation.py  x3 seeds (RMPC_PERTURB=1)   -> data/sim/pipeline/exc_s*
  2. scripts/train_residual.py  (last run held out)         -> data/sim/pipeline/models
  3. experiments/track.py       (RMPC_PERTURB=1)            -> data/sim/pipeline/track
  4. scripts/eval_prediction.py on the held-out excitation run
  5. scripts/eval_tracking.py   -> data/sim/pipeline/report (tables + figures)

Expected outcome: the residual MPCs beat the nominal MPC, most on the fast
circle. The perturbation magnitudes are guesses (rmpc/perturbed_sim.py); this
validates the pipeline, not the size of the effect on real GRITSBots.
"""
import argparse
import os
import shutil
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def sh(args, env=None, quiet=True):
    full_env = dict(os.environ, **(env or {}))
    print("$", " ".join(os.path.relpath(a, REPO) if os.path.isabs(a) else a for a in args), flush=True)
    res = subprocess.run([sys.executable] + args, cwd=REPO, env=full_env, capture_output=quiet, text=True)
    if res.returncode != 0:
        print(res.stdout[-3000:] if res.stdout else "", res.stderr[-3000:] if res.stderr else "")
        raise SystemExit(f"step failed: {args}")
    return res.stdout


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=os.path.join(REPO, "data", "sim", "pipeline"))
    a = ap.parse_args(argv)

    out = a.out
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out)
    dur = "40" if a.quick else "180"
    for s in (1, 2, 3):
        sh(["experiments/excitation.py"], env=dict(RMPC_PERTURB="1", RMPC_SEED=str(s), RMPC_DURATION=dur,
                                                    RMPC_OUT=os.path.join(out, f"exc_s{s}")))
    print(sh(["scripts/train_residual.py", "--runs", os.path.join(out, "exc_s*"),
              "--val-runs", os.path.join(out, "exc_s3"), "--out", os.path.join(out, "models")]))
    sh(["experiments/track.py"], env=dict(RMPC_PERTURB="1", RMPC_MODELS_DIR=os.path.join(out, "models"),
                                          RMPC_OUT=os.path.join(out, "track"),
                                          RMPC_LAPS="0.5" if a.quick else "2"))
    print(sh(["scripts/eval_prediction.py", "--runs", os.path.join(out, "exc_s3"),
              "--models", f"gp={out}/models/gp.npz", f"nn={out}/models/nn.npz",
              "--out", os.path.join(out, "report")]))
    print(sh(["scripts/eval_tracking.py", "--runs", os.path.join(out, "track"),
              "--out", os.path.join(out, "report")]))


if __name__ == "__main__":
    main()
