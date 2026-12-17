"""Kanayama et al. (ICRA 1990) stable tracking law for a unicycle.

Used to warm-start the MPC and as a fallback when a solve fails.

    e = R(theta)^T (x_ref - x)          (error in the robot frame)
    v = v_r cos(e_th) + Kx e_x
    w = w_r + v_r (Ky e_y + Kth sin(e_th))
"""
import numpy as np

from rmpc.dynamics import wrap_angle, project_to_limits


def kanayama(x, x_ref, u_ref, kx=2.0, ky=40.0, kth=5.0):
    """x, x_ref: (3,), u_ref: (2,) -> u (2,), already inside actuator limits."""
    dx, dy = x_ref[0] - x[0], x_ref[1] - x[1]
    c, s = np.cos(x[2]), np.sin(x[2])
    ex = c * dx + s * dy
    ey = -s * dx + c * dy
    eth = wrap_angle(x_ref[2] - x[2])
    vr, wr = u_ref
    v = vr * np.cos(eth) + kx * ex
    w = wr + vr * (ky * ey + kth * np.sin(eth))
    return project_to_limits(np.array([v, w]))[0]


def go_to_point(x, target, v_nom=0.12, k_w=3.0, turn_thresh=0.5):
    """Turn in place toward target, then drive with heading correction."""
    d = np.asarray(target[:2]) - x[:2]
    desired = np.arctan2(d[1], d[0])
    err = wrap_angle(desired - x[2])
    if abs(err) > turn_thresh:
        u = np.array([0.0, k_w * err])
    else:
        u = np.array([v_nom * np.cos(err), k_w * err])
    return project_to_limits(u)[0]
