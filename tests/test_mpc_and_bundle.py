"""MPC behaviour and the Robotarium upload bundles (slower; ~1 min)."""
import os
import subprocess
import sys

import numpy as np
import pytest

from rmpc.dynamics import wheel_limit_rows, wrap_angle
from rmpc.features import measured_velocity
from rmpc.mpc import MPC, MPCConfig
from rmpc.references import make_reference

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_tracking_velocity_filters_repeated_shared_pose():
    from rmpc.dynamics import DT
    from rmpc.runners import _tracking_velocity_with_repeated_poses

    poses = np.zeros((6, 3, 2))
    speeds = np.array([0.10, 0.15])
    poses[:, 0] = np.array([0, 1, 1, 3, 3, 3])[:, None] * DT * speeds
    poses[:, 1, 1] = 0.5
    velocity = np.zeros((2, 2))
    estimates = []
    for step in range(len(poses)):
        velocity = _tracking_velocity_with_repeated_poses(poses, step, velocity)
        estimates.append(velocity)

    np.testing.assert_allclose(np.asarray(estimates)[:, :, 0], [speeds * n for n in (0, 1, 1, 1, 1, 0)])
    np.testing.assert_allclose(np.asarray(estimates)[:, :, 1], 0)


class ZeroResidual:
    kind = "zero"

    def mean(self, Z):
        return np.zeros((len(np.atleast_2d(Z)), 3))


class ConstResidual(ZeroResidual):
    """Robot is 10% slower than commanded: body-frame forward residual = -0.1 v_cmd."""

    def mean(self, Z):
        Z = np.atleast_2d(Z)
        out = np.zeros((len(Z), 3))
        out[:, 0] = -0.1 * Z[:, 2]
        return out

    def casadi_mean(self, z):
        import casadi as ca
        return ca.vertcat(-0.1 * z[2], 0, 0)


def _track(controller_residual, true_residual=None, kind="circle", speed="fast", steps=500, backend="sqp"):
    """Closed loop against a known 'true' plant = nominal + true_residual."""
    from rmpc.dynamics import f_nominal
    from rmpc.features import make_features, residual_to_world_step
    ref = make_reference(kind, 1, speed)
    mpc = MPC(MPCConfig(), controller_residual, backend)
    x = ref.at(0)[0][0]
    x_prev, u_prev = x.copy(), np.zeros(2)
    errs, us = [], []
    for k in range(steps):
        xr, ur = ref.window(k, mpc.cfg.horizon)
        vm = measured_velocity(x_prev, x)
        u, info = mpc(x, u_prev, vm, xr, ur)
        us.append(u)
        nxt = f_nominal(x, u)
        if true_residual is not None:
            y = true_residual.mean(make_features(vm, u, u_prev)[None])[0]
            nxt = nxt + residual_to_world_step(x[2], y)
            nxt[2] = wrap_angle(nxt[2])
        x_prev, x, u_prev = x, nxt, u
        e = x - ref.at(k + 1)[0][0]
        errs.append(np.hypot(e[0], e[1]))
    return np.array(errs), np.array(us)


def test_zero_residual_equals_nominal():
    e0, u0 = _track(None, steps=150)
    e1, u1 = _track(ZeroResidual(), steps=150)
    np.testing.assert_allclose(u1, u0, atol=1e-6)
    np.testing.assert_allclose(e1, e0, atol=1e-8)


def test_nominal_mpc_tracks_and_respects_limits():
    errs, us = _track(None, steps=500)
    assert np.sqrt(np.mean(errs[100:] ** 2)) < 2e-3
    G, h = wheel_limit_rows()
    assert np.all(us @ G.T <= h + 1e-9)


@pytest.mark.parametrize("backend", ["sqp", "casadi"])
def test_forward_speed_limits_apply_to_the_whole_plan(backend):
    if backend == "casadi":
        pytest.importorskip("casadi")
    cfg = MPCConfig(forward_speed_max=0.18)
    mpc = MPC(cfg, backend=backend)
    for target, expected_speed in [(-0.5, 0.0), (0.5, 0.18)]:
        x_ref = np.zeros((cfg.horizon + 1, 3))
        x_ref[1:, 0] = target
        u_ref = np.zeros((cfg.horizon, 2))
        u_ref[:, 0] = target
        mpc.reset()
        _, info = mpc(np.zeros(3), np.zeros(2), np.zeros(2), x_ref, u_ref)
        assert info["ok"]
        speed = info["u_pred"][:, 0]
        assert np.all((0.0 <= speed) & (speed <= 0.18))
        assert speed[0] == pytest.approx(expected_speed, abs=1e-6)


def test_known_residual_beats_nominal_on_slipping_plant():
    plant = ConstResidual()
    e_nom, _ = _track(None, plant, steps=500)
    e_res, _ = _track(plant, plant, steps=500)
    rms = lambda e: np.sqrt(np.mean(e[100:] ** 2))  # noqa: E731
    assert rms(e_res) < 0.5 * rms(e_nom), (rms(e_res), rms(e_nom))


def test_casadi_backend_agrees_with_sqp():
    pytest.importorskip("casadi")
    plant = ConstResidual()
    e_sqp, _ = _track(plant, plant, steps=200)
    e_ca, _ = _track(plant, plant, steps=200, backend="casadi")
    assert abs(np.sqrt(np.mean(e_sqp[50:] ** 2)) - np.sqrt(np.mean(e_ca[50:] ** 2))) < 5e-4


# ---------------------------------------------------------------- bundles

def _bundle(script, tmp_path, real=False, models=None):
    sys.path.insert(0, os.path.join(REPO, "experiments"))
    try:
        import bundle
    finally:
        sys.path.pop(0)
    return bundle.bundle(os.path.join(REPO, script), real=real, models=models, out_dir=str(tmp_path))[0]


BLOCK_RMPC = ("import sys, runpy; sys.modules['rmpc'] = None; "  # any rmpc import now fails
              "runpy.run_path(sys.argv[1], run_name='__main__')")


def _run_bundled(path, tmp_path, env):
    full = dict(os.environ, RMPC_OUT=str(tmp_path / "out"), MPLBACKEND="Agg", **env)
    res = subprocess.run([sys.executable, "-c", BLOCK_RMPC, path], cwd=str(tmp_path), env=full,
                         capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    return res.stdout


def test_bundled_excitation_runs_without_rmpc(tmp_path):
    path = _bundle("experiments/excitation.py", tmp_path)
    out = _run_bundled(path, tmp_path, {"RMPC_DURATION": "5", "RMPC_SEED": "3"})
    assert "EXPERIMENT COMPLETE" in out
    for f in ("poses", "cmd", "cmd_raw", "encoders", "mode", "t_wall", "config"):
        assert (tmp_path / "out" / f"{f}.npy").is_file()


def test_bundled_track_with_embedded_models(tmp_path):
    from tests.test_core import _toy_data
    from rmpc.residual import GPResidual, NNResidual
    Z, Y = _toy_data(400)
    GPResidual.fit(Z, 0.01 * Y, max_points=50).save(tmp_path / "gp.npz")
    NNResidual.fit(Z, 0.01 * Y, max_iter=100).save(tmp_path / "nn.npz")
    path = _bundle("experiments/track.py", tmp_path,
                   models={"gp": str(tmp_path / "gp.npz"), "nn": str(tmp_path / "nn.npz")})
    out = _run_bundled(path, tmp_path, {"RMPC_LAPS": "0.1"})
    assert "models loaded: ['gp', 'nn']" in out and "EXPERIMENT COMPLETE" in out
    mode = np.load(tmp_path / "out" / "mode.npy")
    assert {1, 2, 3} <= set(np.unique(mode).tolist())       # nominal, gp, nn all ran


def test_real_flag_flips_local_sim(tmp_path):
    for script in ("experiments/excitation.py", "experiments/track.py", "experiments/probe_server.py"):
        text = open(_bundle(script, tmp_path, real=True)).read()
        assert "\nLOCAL_SIM = False" in text and "\nLOCAL_SIM = True" not in text
        assert "from rmpc" not in text.replace("# bundled: from rmpc", "")
