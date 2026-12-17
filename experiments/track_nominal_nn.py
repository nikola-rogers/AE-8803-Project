"""Compare nominal MPC with the four-step NN trained on filtered hardware data."""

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
    schedule=["nominal", "nn", "nominal"],
    laps_per_segment=2,
    warmup_s=10.0,
    warmup_controller="nominal",
    settle_s=2.0,
    horizon=15,
    delay_steps=4,
    command_history=6,
    mpc=dict(qf_scale=1.0, forward_speed_max=0.18),
    backend="sqp",
    use_barrier=True,
    compact_log=True,
    filter_repeated_poses=True,
    wheel_speed_margin=1e-6,
)


def run_nominal_nn_comparison(out_dir=".", local_sim=LOCAL_SIM, robotarium_cls=None):
    import cvxopt  # Required by the SQP backend on hardware.

    encoded = globals().get("_EMBEDDED_MODELS", {}).get("nn")
    if encoded:
        weights = base64.b64decode(encoded)
    elif local_sim:
        models = Path(__file__).resolve().parents[1] / "models"
        directory = models / "20261211_track_02_residual_comparison_pose_filtered"
        weights = (directory / "all_excitation_lag4.npz").read_bytes()
    else:
        raise RuntimeError("Embed all_excitation_lag4.npz using bundle.py --models nn=path/to/model.npz")
    model = load_residual(weights)
    delay, history = CONFIG["delay_steps"], CONFIG["command_history"]
    if (model.kind, model.delay_steps, model.command_history, model.std.zm.size) != ("nn", delay, history, 4 + 2 * history):
        raise ValueError(f"Expected an NN with a {delay}-step delay and {history} previous commands")
    cfg = dict(CONFIG, local_sim=local_sim,
               residual_model_sha256={"nn": hashlib.sha256(weights).hexdigest()})
    return run_tracking(cfg, models={"nn": model}, robotarium_cls=robotarium_cls, out_dir=out_dir)


if __name__ == "__main__":
    run_nominal_nn_comparison(out_dir=os.environ.get("RMPC_OUT", "."))
