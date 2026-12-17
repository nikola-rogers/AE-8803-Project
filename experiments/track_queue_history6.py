"""Three-path Robotarium comparison using queued nominal, GP and NN MPC."""
import base64
import hashlib
import os
from pathlib import Path

from rmpc.residual import load_residual
from rmpc.runners import run_tracking

LOCAL_SIM = True
CONFIG = dict(
    robots=[
        {"slot": 0, "kind": "circle", "speed": "mid"},
        {"slot": 1, "kind": "circle", "speed": "fast"},
        {"slot": 2, "kind": "figure8", "speed": "fast"},
    ],
    schedule=["nominal", "gp", "nn", "nominal"],
    laps_per_segment=2,
    warmup_s=10.0,
    warmup_controller="nominal",
    settle_s=2.0,
    horizon=15,
    delay_steps=6,
    mpc=dict(qf_scale=1.0, forward_speed_max=0.18),
    backend="sqp",
    use_barrier=True,
    compact_log=True,
)


def run_history_comparison(out_dir=".", local_sim=LOCAL_SIM, robotarium_cls=None):
    import cvxopt  # Required by this hardware experiment's SQP backend.

    names = ("gp", "nn")
    embedded = globals().get("_EMBEDDED_MODELS", {})
    if embedded:
        weights = {name: base64.b64decode(embedded[name]) for name in names}
    elif local_sim:
        default_dir = Path(__file__).resolve().parents[1] / "models" / "queue_history6"
        directory = Path(os.environ.get("RMPC_MODELS_DIR", default_dir))
        weights = {name: (directory / f"{name}.npz").read_bytes() for name in names}
    else:
        raise RuntimeError("Embed the six-history GP and NN using bundle.py --models")

    models = {name: load_residual(weights[name]) for name in names}
    for name, model in models.items():
        if (model.delay_steps, model.command_history, len(model.std.zm)) != (6, 6, 16):
            raise ValueError(f"{name} must be trained with --delay-steps 6 --command-history 6")
    hashes = {name: hashlib.sha256(weights[name]).hexdigest() for name in names}
    cfg = dict(CONFIG, local_sim=local_sim, command_history=6, residual_model_sha256=hashes)
    return run_tracking(cfg, models=models, robotarium_cls=robotarium_cls, out_dir=out_dir)


if __name__ == "__main__":
    run_history_comparison(out_dir=os.environ.get("RMPC_OUT", "."))
