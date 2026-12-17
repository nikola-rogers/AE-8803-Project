"""Small shims so one script runs on both the bundled simulator and the server.

The Robotarium server runs a newer rps than robotarium_python_simulator/:
  * the unicycle barrier certificate was renamed
  * call_at_scripts_end() became debug()
(Same workaround as project_3b/scripts/robotarium_experiment.py.)
"""
import rps.robotarium as robotarium
from rps.utilities import barrier_certificates as _bc


def make_uni_barrier():
    fn = getattr(_bc, "create_uni_barrier_certificate_with_boundary", None)  # server
    if fn is None:
        fn = getattr(_bc, "create_unicycle_barrier_certificate_with_boundary")  # bundled sim
    return fn()


def finish(r):
    if hasattr(r, "debug"):
        r.debug()                 # Robotarium server
    else:
        r.call_at_scripts_end()   # bundled simulator


def make_robotarium(n_robots, initial_conditions, local_sim, robotarium_cls=None):
    cls = robotarium_cls or robotarium.Robotarium
    return cls(
        number_of_robots=n_robots,
        show_figure=not local_sim,
        sim_in_real_time=not local_sim,
        initial_conditions=initial_conditions,
    )
