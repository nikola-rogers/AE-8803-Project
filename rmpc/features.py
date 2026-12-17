"""Residual input z_k and target definitions (shared by training and the MPC).

Proposal eq. (1):  x_{k+1} = f(x_k, u_k) + r(z_k)

z_k = [v_meas_k, w_meas_k, v_cmd_k, w_cmd_k, v_cmd_{k-1}, w_cmd_{k-1}]

  * v_meas_k, w_meas_k: velocity actually achieved over the previous step,
    from pose differences (x_{k-1} -> x_k), expressed in the body frame at
    theta_{k-1}. For forward-Euler motion this recovers (v, w) exactly.
  * the previous command lets the model capture actuation delay.

The residual is learned in the BODY frame at theta_k and divided by DT, so
targets are velocities (m/s, rad/s) and do not depend on the robot heading:

  y_k = R(theta_k)^T (x_{k+1} - f(x_k, u_k)) / DT        (heading part wrapped)
  r(z_k) (world, per step) = R(theta_k) y_hat(z_k) * DT
"""
import numpy as np

from rmpc.dynamics import DT, f_nominal, wrap_angle, world_to_body, body_to_world

FEATURE_NAMES = ["v_meas", "w_meas", "v_cmd", "w_cmd", "v_prev", "w_prev"]
TARGET_NAMES = ["r_forward", "r_lateral", "r_heading"]
N_FEATURES = len(FEATURE_NAMES)


def measured_velocity(x_prev, x, dt=DT):
    """(…,3),(…,3) -> (…,2) achieved (v, w) over one step."""
    x_prev = np.asarray(x_prev, dtype=float)
    x = np.asarray(x, dtype=float)
    d = np.empty(np.broadcast_shapes(x_prev.shape, x.shape))
    d[..., :2] = x[..., :2] - x_prev[..., :2]
    d[..., 2] = wrap_angle(x[..., 2] - x_prev[..., 2])
    body = world_to_body(x_prev[..., 2], d)
    return np.stack([body[..., 0], body[..., 2]], axis=-1) / dt


def make_features(v_meas, u, u_prev):
    """(…,2),(…,2),(…,2) -> (…,6)"""
    return np.concatenate([np.asarray(v_meas, float), np.asarray(u, float),
                           np.asarray(u_prev, float)], axis=-1)


def make_history_features(v_meas, commands):
    """Achieved velocity followed by effective commands, newest first."""
    v_meas, commands = np.asarray(v_meas, float), np.asarray(commands, float)
    return np.concatenate([v_meas, commands.reshape((*v_meas.shape[:-1], -1))], axis=-1)


def residual_target(x, u, x_next, dt=DT):
    """Body-frame residual velocity y_k (…,3) from logged data."""
    d = np.asarray(x_next, float) - f_nominal(x, u, dt)
    d[..., 2] = wrap_angle(d[..., 2])
    return world_to_body(np.asarray(x, float)[..., 2], d) / dt


def residual_to_world_step(theta, y_body, dt=DT):
    """Body-frame residual velocity -> world-frame state increment for one step."""
    return body_to_world(theta, np.asarray(y_body, float) * dt)
