"""Robotarium simulator with made-up hardware non-idealities. LOCAL ONLY.

The bundled simulator integrates a perfect unicycle, so a residual learned on
it is ~0. This wrapper adds the effects the proposal targets (actuation delay,
motor deadband, speed-dependent slip, lag) so the whole pipeline
(collect -> train -> residual MPC -> evaluate) can be exercised before real
data exists. The numbers below are guesses, NOT identified from hardware.

Never bundled into Robotarium uploads (bundle.py excludes it).
"""
from collections import deque
from dataclasses import dataclass

import numpy as np
from rps.robotarium import Robotarium


@dataclass
class Perturbation:
    delay_steps: int = 1          # commands take effect this many steps late
    wheel_deadband: float = 1.0   # rad/s of wheel speed below which motors stall
    lag_alpha: float = 0.5        # first-order velocity lag (0 = none)
    kv: float = 0.10              # forward speed loss at V_MAX (fraction)
    kw: float = 0.20              # turn-rate loss at V_MAX (fraction)
    k_lat: float = 0.05           # s, outward lateral skid  v_lat = -k_lat * v * w
    pose_noise_xy: float = 5e-4   # m, measurement noise on get_poses()
    pose_noise_th: float = 3e-3   # rad
    seed: int = 0

    @classmethod
    def none(cls):
        return cls(delay_steps=0, wheel_deadband=0.0, lag_alpha=0.0, kv=0.0, kw=0.0,
                   k_lat=0.0, pose_noise_xy=0.0, pose_noise_th=0.0)


class PerturbedRobotarium(Robotarium):
    def __init__(self, *args, perturbation=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.pert = perturbation if perturbation is not None else Perturbation()
        n = self.number_of_robots
        self._queue = deque([np.zeros((2, n)) for _ in range(self.pert.delay_steps)])
        self._u_eff = np.zeros((2, n))
        self._rng = np.random.default_rng(self.pert.seed)

    def get_poses(self):
        p = super().get_poses()
        n = p.shape[1]
        p[:2] += self._rng.normal(0.0, self.pert.pose_noise_xy, (2, n))
        p[2] += self._rng.normal(0.0, self.pert.pose_noise_th, n)
        p[2] = np.arctan2(np.sin(p[2]), np.cos(p[2]))
        return p

    def _effective(self, cmd):
        pt = self.pert
        # delay
        self._queue.append(cmd.copy())
        u = self._queue.popleft()
        # motor deadband (per wheel), rescaled so full speed is still reachable
        w = self._uni_to_diff(u)
        wmax = self.max_wheel_velocity
        db = pt.wheel_deadband
        if db > 0:
            mag = np.maximum(np.abs(w) - db, 0.0) * (wmax / (wmax - db))
            w = np.sign(w) * mag
        u = self._diff_to_uni(w)
        # speed-dependent loss of authority
        speed_frac = np.abs(u[0]) / self.max_linear_velocity
        u[0] *= 1.0 - pt.kv * speed_frac
        u[1] *= 1.0 - pt.kw * speed_frac
        # first-order lag
        self._u_eff = pt.lag_alpha * self._u_eff + (1.0 - pt.lag_alpha) * u
        return self._u_eff.copy()

    def step(self):
        cmd = self._threshold(self.velocities.copy())
        u_eff = self._effective(cmd)
        self.velocities = u_eff
        th0 = self.poses[2].copy()
        super().step()
        # outward lateral skid, applied in the body frame at the start heading
        v_lat = -self.pert.k_lat * u_eff[0] * u_eff[1]
        self.poses[0] += -np.sin(th0) * v_lat * self.time_step
        self.poses[1] += np.cos(th0) * v_lat * self.time_step
