"""Fast unit tests: model, limits, references, features, residual models, data."""
import numpy as np
import pytest

from rmpc.dynamics import (DT, f_nominal, project_to_limits, rps_threshold, wheel_limit_rows,
                           world_to_body, body_to_world, wrap_angle)
from rmpc.features import measured_velocity, residual_target, make_features
from rmpc.references import SPEEDS, make_reference
from rmpc.residual import GPResidual, NNResidual, load_residual


def test_nominal_matches_rps_step():
    from rps.robotarium import Robotarium
    rng = np.random.default_rng(0)
    x0 = np.array([[0.1], [-0.2], [0.7]])
    r = Robotarium(number_of_robots=1, show_figure=False, sim_in_real_time=False, initial_conditions=x0.copy())
    x = r.get_poses()[:, 0]
    for _ in range(50):
        u = project_to_limits([rng.uniform(0, 0.2), rng.uniform(-2, 2)])[0]
        r.set_velocities(np.arange(1), u.reshape(2, 1))
        r.step()
        x_sim = r.get_poses()[:, 0]
        np.testing.assert_allclose(x_sim, f_nominal(x, u), atol=1e-12)
        x = x_sim


def test_threshold_matches_rps_and_projection_is_feasible():
    from rps.robotarium import Robotarium
    r = Robotarium(number_of_robots=1, show_figure=False, sim_in_real_time=False,
                   initial_conditions=np.zeros((3, 1)))
    rng = np.random.default_rng(1)
    U = np.column_stack([rng.uniform(-0.4, 0.4, 200), rng.uniform(-6, 6, 200)])
    np.testing.assert_allclose(rps_threshold(U), r._threshold(U.T).T, atol=1e-12)
    G, h = wheel_limit_rows()
    P = project_to_limits(U)
    assert np.all(P @ G.T <= h + 1e-12)
    # feasible commands pass through both unchanged
    np.testing.assert_allclose(rps_threshold(P), P, atol=1e-12)
    np.testing.assert_allclose(project_to_limits(P), P, atol=1e-12)


@pytest.mark.parametrize("kind", ["circle", "figure8"])
@pytest.mark.parametrize("speed", ["slow", "mid", "fast"])
def test_references_feasible_and_consistent(kind, speed):
    for slot in range(3):
        ref = make_reference(kind, slot, speed)
        assert ref.check_feasible()
    k = np.arange(0, 3 * ref.steps_per_lap())
    x, u = ref.at(k)
    # feed-forward reproduces the path under the nominal model (to discretization error)
    pred = f_nominal(x[:-1], u[:-1])
    err = pred - x[1:]
    err[:, 2] = wrap_angle(err[:, 2])
    assert np.abs(err[:, :2]).max() < 1e-4
    assert np.abs(err[:, 2]).max() < 5e-3
    assert np.allclose(u[:, 0], SPEEDS[kind][speed])


def test_measured_velocity_and_target_on_nominal_data():
    rng = np.random.default_rng(2)
    x = np.array([0.0, 0.0, 0.3])
    xs, us = [x], []
    for _ in range(30):
        u = project_to_limits([rng.uniform(0, 0.2), rng.uniform(-2, 2)])[0]
        us.append(u)
        xs.append(f_nominal(xs[-1], u))
    xs, us = np.array(xs), np.array(us)
    np.testing.assert_allclose(measured_velocity(xs[:-1], xs[1:]), us, atol=1e-10)
    np.testing.assert_allclose(residual_target(xs[:-1], us, xs[1:]), 0.0, atol=1e-10)
    d = rng.normal(size=(5, 3))
    th = rng.uniform(-3, 3, 5)
    np.testing.assert_allclose(body_to_world(th, world_to_body(th, d)), d, atol=1e-12)
    assert make_features(us[1:3], us[1:3], us[0:2]).shape == (2, 6)


def _toy_data(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    Z = np.column_stack([rng.uniform(0, 0.2, n), rng.uniform(-2, 2, n), rng.uniform(0, 0.2, n),
                         rng.uniform(-2, 2, n), rng.uniform(0, 0.2, n), rng.uniform(-2, 2, n)])
    Y = np.column_stack([-0.1 * Z[:, 2] + 0.5 * (Z[:, 4] - Z[:, 2]),
                         -0.05 * Z[:, 2] * Z[:, 3],
                         -0.2 * Z[:, 3] * Z[:, 2] / 0.2 + 0.4 * (Z[:, 5] - Z[:, 3])])
    return Z, Y + rng.normal(0, 1e-3, Y.shape)


@pytest.mark.parametrize("cls", [GPResidual, NNResidual])
def test_residual_fit_save_load(tmp_path, cls):
    Z, Y = _toy_data()
    model = cls.fit(Z[:1200], Y[:1200], **({"max_points": 150} if cls is GPResidual else {}))
    pred = model.mean(Z[1200:])
    r2 = 1 - ((Y[1200:] - pred) ** 2).sum(0) / ((Y[1200:] - Y[1200:].mean(0)) ** 2).sum(0)
    assert np.all(r2 > 0.9), r2
    path = tmp_path / f"{cls.kind}.npz"
    model.save(path)
    again = load_residual(str(path))
    np.testing.assert_allclose(again.mean(Z[:50]), model.mean(Z[:50]), atol=1e-12)
    np.testing.assert_allclose(load_residual(model.to_bytes()).mean(Z[:5]), model.mean(Z[:5]), atol=1e-12)


@pytest.mark.parametrize("cls", [GPResidual, NNResidual])
def test_casadi_expression_matches_numpy(cls):
    ca = pytest.importorskip("casadi")
    Z, Y = _toy_data(400)
    model = cls.fit(Z, Y, **({"max_points": 60} if cls is GPResidual else {"max_iter": 200}))
    z = ca.SX.sym("z", 6)
    fn = ca.Function("r", [z], [model.casadi_mean(z)])
    for row in Z[:5]:
        np.testing.assert_allclose(np.array(fn(row)).ravel(), model.mean(row[None])[0], atol=1e-9)


def test_gp_variance_optional():
    Z, Y = _toy_data(500)
    g = GPResidual.fit(Z, Y, max_points=80, keep_variance=True)
    mean, var = g.predict(Z[:10])
    assert var.shape == (10, 3) and np.all(var >= 0)
    assert GPResidual.fit(Z, Y, max_points=80).predict(Z[:3])[1] is None


def test_dataset_excludes_barrier_steps():
    from rmpc.data import build_dataset, valid_step_mask
    T, N = 40, 2
    P = np.zeros((T, 3, N))
    C = np.tile(np.array([0.1, 0.5])[None, :, None], (T, 1, N))
    for k in range(T - 1):
        P[k + 1] = np.stack([f_nominal(P[k, :, i], C[k, :, i]) for i in range(N)], 1)
    Craw = C.copy()
    Craw[10, 0, 1] = 0.2          # barrier changed robot 1's command at step 10
    run = dict(poses=P, cmd=C, cmd_raw=Craw, mode=np.zeros((T, N), int), config={"local_sim": True})
    m = valid_step_mask(run)
    assert not m[10, 1] and not m[11, 1] and m[10, 0]
    assert not m[0].any() and not m[-1].any()
    Z, Y, meta = build_dataset([run])
    assert len(Z) == m.sum()
    np.testing.assert_allclose(Y, 0.0, atol=1e-10)


def test_delayed_training_and_rollout_use_the_same_command_history():
    from rmpc.data import build_dataset
    from rmpc.mpc import rollout

    delay, history = 6, 6
    steps = np.arange(40)
    commands = np.column_stack([0.05 + 0.002 * steps, 0.04 * steps])
    poses = np.zeros((len(steps), 3))
    for k in range(len(steps) - 1):
        effective = commands[k - delay] if k >= delay else np.zeros(2)
        poses[k + 1] = f_nominal(poses[k], effective)
    run = dict(poses=poses[:, :, None], cmd=commands[:, :, None],
               cmd_raw=commands[:, :, None], config={"local_sim": True})
    z, y, meta = build_dataset([run], delay_steps=delay, command_history=history)
    assert meta["step"][0] == delay + history
    np.testing.assert_allclose(y, 0, atol=1e-10)
    np.testing.assert_array_equal(z[0, 2:].reshape(7, 2), commands[6::-1])

    k = delay + history
    _, rolled_features, _ = rollout(poses[k], commands[k-delay:k-delay+4],
                                    commands[k-delay-1], measured_velocity(poses[k-1], poses[k]),
                                    u_history=commands[k-delay-1::-1])
    np.testing.assert_allclose(rolled_features, z[:4], atol=1e-12)
