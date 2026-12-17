"""Excitation run: collect residual-training data on the Robotarium.

Three robots, one per arena slot (x = -1, 0, +1), each cycling through
step / sine-sweep / random command blocks. A leash brings a robot back toward
its slot centre when it wanders, so robots stay >= 0.3 m apart and the safety
barrier stays inactive (steps where it does act are dropped in training).

Local:   python experiments/excitation.py                (plain simulator)
         RMPC_PERTURB=1 python experiments/excitation.py (sim with fake slip/delay)
Upload:  python experiments/bundle.py experiments/excitation.py --real
         -> upload dist/excitation_upload.py
"""
import os

LOCAL_SIM = True   # bundle.py --real rewrites this to False

CONFIG = dict(
    n_robots=3,
    duration_s=180.0,
    seed=None,           # None = new random seed each submission (printed to log)
    use_barrier=True,
)

from rmpc.runners import run_excitation


def main():
    cfg = dict(CONFIG, local_sim=LOCAL_SIM)
    if "RMPC_DURATION" in os.environ:
        cfg["duration_s"] = float(os.environ["RMPC_DURATION"])
    if "RMPC_SEED" in os.environ:
        cfg["seed"] = int(os.environ["RMPC_SEED"])
    cls = None
    if LOCAL_SIM and os.environ.get("RMPC_PERTURB", "0") == "1":
        from rmpc.perturbed_sim import PerturbedRobotarium
        cls = PerturbedRobotarium
        cfg["perturbed_sim"] = True
    run_excitation(cfg, robotarium_cls=cls, out_dir=os.environ.get("RMPC_OUT", "."))


if __name__ == "__main__":
    main()
