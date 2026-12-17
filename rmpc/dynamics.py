"""Nominal GRITSBot model and actuator limits.

All constants mirror rps/robotarium_abc.py so the nominal model used by the
MPC is exactly the model the bundled simulator integrates (forward Euler,
dt = 0.033 s). The learned residual is defined relative to this model.

State  x = (px, py, theta)    shape (3,) or (n, 3)
Input  u = (v, omega)         shape (2,) or (n, 2)
"""
import numpy as np

DT = 0.033                 # s, Robotarium control period
WHEEL_RADIUS = 0.016       # m
BASE_LENGTH = 0.105        # m, wheel separation used by rps thresholding
V_MAX = 0.2                # m/s
W_MAX = 2 * 0.2 / 0.11     # rad/s, rps max_angular_velocity (~3.64)
W_MAX_BARRIER = np.pi      # rad/s, rps si->uni mapping clips omega here
HALF_BASE = BASE_LENGTH / 2

# Arena boundary used by rps (_validate and barrier certificates).
ARENA_X = (-1.6, 1.6)
ARENA_Y = (-1.0, 1.0)


def wrap_angle(a):
    """Wrap angle(s) to (-pi, pi]."""
    return np.arctan2(np.sin(a), np.cos(a))


def f_nominal(x, u, dt=DT):
    """One forward-Euler unicycle step. Works on (3,)/(2,) or (n,3)/(n,2)."""
    x = np.asarray(x, dtype=float)
    u = np.asarray(u, dtype=float)
    th = x[..., 2]
    out = np.empty(np.broadcast_shapes(x.shape[:-1], u.shape[:-1]) + (3,))
    out[..., 0] = x[..., 0] + dt * np.cos(th) * u[..., 0]
    out[..., 1] = x[..., 1] + dt * np.sin(th) * u[..., 0]
    out[..., 2] = wrap_angle(th + dt * u[..., 1])
    return out


def jacobians_nominal(x, u, dt=DT):
    """A = df/dx, B = df/du for a single (3,), (2,) pair."""
    th, v = float(x[2]), float(u[0])
    c, s = np.cos(th), np.sin(th)
    A = np.array([[1.0, 0.0, -dt * s * v],
                  [0.0, 1.0,  dt * c * v],
                  [0.0, 0.0,  1.0]])
    B = np.array([[dt * c, 0.0],
                  [dt * s, 0.0],
                  [0.0,    dt]])
    return A, B


def rot2(theta):
    """2D rotation matrices, shape (..., 2, 2)."""
    theta = np.asarray(theta, dtype=float)
    c, s = np.cos(theta), np.sin(theta)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


def world_to_body(theta, d_world):
    """Rotate world-frame (dx, dy, dth) increments into the body frame at theta."""
    d_world = np.asarray(d_world, dtype=float)
    c, s = np.cos(theta), np.sin(theta)
    out = np.array(d_world, dtype=float, copy=True)
    out[..., 0] = c * d_world[..., 0] + s * d_world[..., 1]
    out[..., 1] = -s * d_world[..., 0] + c * d_world[..., 1]
    return out


def body_to_world(theta, d_body):
    """Inverse of world_to_body."""
    d_body = np.asarray(d_body, dtype=float)
    c, s = np.cos(theta), np.sin(theta)
    out = np.array(d_body, dtype=float, copy=True)
    out[..., 0] = c * d_body[..., 0] - s * d_body[..., 1]
    out[..., 1] = s * d_body[..., 0] + c * d_body[..., 1]
    return out


# ---------------------------------------------------------------- limits

def wheel_limit_rows():
    """Linear inequality G u <= h describing what the robots can execute.

    |v +/- (L/2) w| <= V_MAX   (wheel speed limit, what rps thresholds)
    |w| <= W_MAX_BARRIER       (barrier si->uni mapping clips omega)
    """
    G = np.array([[1.0,  HALF_BASE],
                  [1.0, -HALF_BASE],
                  [-1.0,  HALF_BASE],
                  [-1.0, -HALF_BASE],
                  [0.0, 1.0],
                  [0.0, -1.0]])
    h = np.array([V_MAX, V_MAX, V_MAX, V_MAX, W_MAX_BARRIER, W_MAX_BARRIER])
    return G, h


def uni_to_wheels(u):
    """(n,2) unicycle -> (n,2) wheel angular velocities (left, right), as rps."""
    u = np.atleast_2d(u)
    r, l = WHEEL_RADIUS, BASE_LENGTH
    return np.stack([(2 * u[:, 0] - l * u[:, 1]) / (2 * r),
                     (2 * u[:, 0] + l * u[:, 1]) / (2 * r)], axis=1)


def wheels_to_uni(w):
    w = np.atleast_2d(w)
    r, l = WHEEL_RADIUS, BASE_LENGTH
    return np.stack([r / 2 * (w[:, 0] + w[:, 1]), r / l * (w[:, 1] - w[:, 0])], axis=1)


def rps_threshold(u, wheel_speed_margin=0.0):
    """Apply per-wheel saturation, optionally just below the hardware limit.

    Note this clips each wheel independently, which changes the commanded
    curvature. Commands that already satisfy wheel_limit_rows() pass unchanged.
    """
    u = np.atleast_2d(np.asarray(u, dtype=float))
    w = uni_to_wheels(u)
    wmax = (V_MAX - wheel_speed_margin) / WHEEL_RADIUS
    w = np.clip(w, -wmax, wmax)
    return wheels_to_uni(w)


def project_to_limits(u):
    """Scale commands into the feasible set while preserving curvature.

    Use this (instead of rps_threshold) on commands we generate ourselves.
    """
    u = np.atleast_2d(np.array(u, dtype=float))
    u[:, 1] = np.clip(u[:, 1], -W_MAX_BARRIER, W_MAX_BARRIER)
    peak = np.abs(u[:, 0]) + HALF_BASE * np.abs(u[:, 1])
    scale = np.minimum(1.0, V_MAX / np.maximum(peak, 1e-12))
    return u * scale[:, None]
