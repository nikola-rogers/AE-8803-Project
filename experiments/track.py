"""Tracking evaluation run: baseline vs residual-corrected MPC, same robots, same session.

Each robot follows its own reference (circle / figure-eight at a set speed)
continuously. The controller switches every `laps_per_segment` laps following
`schedule`; repeating "nominal" at the end checks for drift over the run
(battery, warm-up). The first `settle_s` of every segment is marked transient
and excluded from the metrics.

Local:   python experiments/track.py                 (uses models/*.npz if present)
         RMPC_PERTURB=1 RMPC_MODELS_DIR=data/sim/models_perturbed python experiments/track.py
Upload:  python experiments/bundle.py experiments/track.py --real
         (embeds models/gp.npz and models/nn.npz) -> upload dist/track_upload.py
"""
import base64
import os

LOCAL_SIM = True   # bundle.py --real rewrites this to False

CONFIG = dict(
    robots=[
        {"slot": 0, "kind": "circle", "speed": "mid"},
        {"slot": 1, "kind": "circle", "speed": "fast"},
        {"slot": 2, "kind": "figure8", "speed": "fast"},
    ],
    schedule=["nominal", "gp", "nn", "nominal"],
    laps_per_segment=2,
    warmup_s=10.0,       # unscored lead-in so the first segment starts converged
    warmup_controller="nominal",
    settle_s=2.0,        # excluded after every controller switch
    horizon=15,
    mpc=dict(qf_scale=1.0, forward_speed_max=0.18),
    backend="sqp",       # "casadi" only if the server probe shows casadi
    use_barrier=True,
)
MODEL_NAMES = ("gp", "nn")   # loaded from models/<name>.npz (or $RMPC_MODELS_DIR)

from rmpc.residual import load_residual
from rmpc.runners import run_tracking

try:
    _EMBEDDED_MODELS          # injected by bundle.py
except NameError:
    _EMBEDDED_MODELS = None


def load_models():
    models = {}
    if _EMBEDDED_MODELS:
        for name, b64 in _EMBEDDED_MODELS.items():
            models[name] = load_residual(base64.b64decode(b64))
        return models
    default_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
    model_dir = os.environ.get("RMPC_MODELS_DIR", default_dir)
    for name in MODEL_NAMES:
        path = os.path.join(model_dir, f"{name}.npz")
        if os.path.isfile(path):
            models[name] = load_residual(path)
    return models


def main():
    cfg = dict(CONFIG, local_sim=LOCAL_SIM)
    if "RMPC_LAPS" in os.environ:
        cfg["laps_per_segment"] = float(os.environ["RMPC_LAPS"])
    models = load_models()
    print("models loaded:", sorted(models))
    cls = None
    if LOCAL_SIM and os.environ.get("RMPC_PERTURB", "0") == "1":
        from rmpc.perturbed_sim import PerturbedRobotarium
        cls = PerturbedRobotarium
        cfg["perturbed_sim"] = True
    run_tracking(cfg, models=models, robotarium_cls=cls, out_dir=os.environ.get("RMPC_OUT", "."))


if __name__ == "__main__":
    main()
