"""Closed reference paths (circles, figure-eights) sampled by arclength.

A Reference is sampled per control step k:  ref.at(k) -> (x_ref (n,3), u_ref (n,2))
with u_ref the feed-forward (v, omega) from the path curvature. Paths are
reparametrized by arclength so speed changes preserve the path, and they loop
forever (heading keeps accumulating 2*pi per lap on circles).

Arena layout: up to three robots, one per "slot" centred at x = -1, 0, +1.
A slot is ~1.0 m wide, so paths stay within +/-0.35 m in x of the centre,
which keeps robots >= 0.3 m apart and the safety barrier inactive.
"""
import numpy as np

from rmpc.dynamics import DT, HALF_BASE, V_MAX, W_MAX_BARRIER, ARENA_X, ARENA_Y

SLOT_CENTERS = [(-1.0, 0.0), (0.0, 0.0), (1.0, 0.0)]
# Fastest speed per path is limited by |v| + (L/2)|w| <= 0.2 m/s at the tightest
# turn, minus margin for feedback corrections.
SPEEDS = {
    "circle": {"slow": 0.07, "mid": 0.11, "fast": 0.15},    # R = 0.30 m
    "figure8": {"slow": 0.06, "mid": 0.10, "fast": 0.13},   # R_min = 0.18 m
}


class Reference:
    def __init__(self, xy, speed, name="path", s0=0.0, n_dense=4000):
        """xy: (M,2) samples of a closed curve (first point not repeated)."""
        xy = np.asarray(xy, dtype=float)
        # periodic central differences for the tangent
        t = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
        th = np.arctan2(t[:, 1], t[:, 0])
        th_closed = np.unwrap(np.append(th, th[0]))
        seg = np.linalg.norm(np.diff(np.vstack([xy, xy[:1]]), axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        self.L = float(s[-1])
        self.lap_turn = float(th_closed[-1] - th_closed[0])
        # resample uniformly in arclength
        s_u = np.linspace(0.0, self.L, n_dense + 1)
        xy_closed = np.vstack([xy, xy[:1]])
        self._s = s_u
        self._x = np.interp(s_u, s, xy_closed[:, 0])
        self._y = np.interp(s_u, s, xy_closed[:, 1])
        self._th = np.interp(s_u, s, th_closed)
        # curvature d(theta)/ds, periodic
        ds = s_u[1] - s_u[0]
        th_ext = np.concatenate([[self._th[-2] - self.lap_turn], self._th, [self._th[1] + self.lap_turn]])
        self._kappa = (th_ext[2:] - th_ext[:-2]) / (2 * ds)
        self.speed = float(speed)
        self.s0 = float(s0)
        self.name = name

    # ------------------------------------------------------------------
    def at(self, k):
        """State and feed-forward input at control step(s) k (int or array)."""
        k = np.atleast_1d(np.asarray(k, dtype=float))
        s_tot = self.s0 + self.speed * DT * k
        lap = np.floor(s_tot / self.L)
        s = s_tot - lap * self.L
        x = np.stack([np.interp(s, self._s, self._x),
                      np.interp(s, self._s, self._y),
                      np.interp(s, self._s, self._th) + lap * self.lap_turn], axis=1)
        x[:, 2] = np.arctan2(np.sin(x[:, 2]), np.cos(x[:, 2]))
        u = np.stack([np.full_like(s, self.speed),
                      self.speed * np.interp(s, self._s, self._kappa)], axis=1)
        return x, u

    def window(self, k, horizon):
        """x_ref (H+1,3) for steps k..k+H and u_ref (H,2) for k..k+H-1."""
        x, u = self.at(np.arange(k, k + horizon + 1))
        return x, u[:-1]

    def steps_per_lap(self):
        return int(np.ceil(self.L / (self.speed * DT)))

    def peak_wheel_speed(self):
        """max |v| + (L/2)|w| along the path (must stay below V_MAX with margin)."""
        return float(self.speed + HALF_BASE * np.max(np.abs(self.speed * self._kappa)))

    def check_feasible(self, margin=0.02):
        """Raise if the feed-forward needs more than (V_MAX - margin) at a wheel,
        or the path leaves the arena."""
        if self.peak_wheel_speed() > V_MAX - margin:
            raise ValueError(f"{self.name}: peak wheel speed {self.peak_wheel_speed():.3f} m/s "
                             f"exceeds {V_MAX - margin:.3f}; lower the speed or enlarge the path")
        if np.max(np.abs(self.speed * self._kappa)) > W_MAX_BARRIER - 0.5:
            raise ValueError(f"{self.name}: turn rate too high")
        pad = 0.15
        if (self._x.min() < ARENA_X[0] + pad or self._x.max() > ARENA_X[1] - pad
                or self._y.min() < ARENA_Y[0] + pad or self._y.max() > ARENA_Y[1] - pad):
            raise ValueError(f"{self.name}: path too close to the arena boundary")
        return True

    def bounds(self):
        return (self._x.min(), self._x.max(), self._y.min(), self._y.max())


class SpeedProfileReference:
    """Traverse a closed reference with piecewise-linear speed in step time."""

    def __init__(self, reference, profile):
        knots = np.asarray(profile, dtype=float)
        if knots.ndim != 2 or knots.shape[1] != 2 or len(knots) < 2:
            raise ValueError("speed_profile needs at least two [time_s, speed_m_s] knots")
        times, speeds = knots.T
        if (not np.isfinite(knots).all() or times[0] != 0
                or np.any(np.diff(times) <= 0) or np.any(speeds <= 0)):
            raise ValueError("speed_profile must start at time zero with increasing times and positive speeds")
        self.name = reference.name + "_speed_profile"
        self._reference = reference
        self._steps = np.arange(int(np.ceil(times[-1] / DT)) + 1)
        self._speeds = np.interp(self._steps * DT, times, speeds)
        self._distance = np.r_[0., DT * np.cumsum(self._speeds[:-1])]

    def at(self, k):
        k = np.atleast_1d(np.asarray(k, dtype=float))
        speed = np.interp(k, self._steps, self._speeds)
        distance = np.interp(k, self._steps, self._distance)
        distance += DT * (np.minimum(k, 0) * self._speeds[0]
                          + np.maximum(k - self._steps[-1], 0) * self._speeds[-1])
        base_speed = self._reference.speed
        x, u = self._reference.at(distance / (base_speed * DT))
        return x, u * (speed / base_speed)[:, None]

    def window(self, k, horizon):
        x, u = self.at(np.arange(k, k + horizon + 1))
        return x, u[:-1]


# ---------------------------------------------------------------- shapes

def circle(center=(0.0, 0.0), radius=0.3, speed=0.11, ccw=True, phase=-np.pi / 2, m=2000):
    phi = np.linspace(0, 2 * np.pi, m, endpoint=False)
    sgn = 1.0 if ccw else -1.0
    ang = phase + sgn * phi
    xy = np.stack([center[0] + radius * np.cos(ang), center[1] + radius * np.sin(ang)], axis=1)
    return Reference(xy, speed, name=f"circle_r{radius:.2f}_v{speed:.2f}")


def figure8(center=(0.0, 0.0), a=0.75, b=0.3, speed=0.10, vertical=True, m=4000):
    """Lissajous figure-eight: long half-axis a, short half-axis b.

    (short, long) = (b sin 2phi, a sin phi). With a=0.75, b=0.3 it fits in one
    slot and its tightest turn radius is ~0.18 m.
    """
    phi = np.linspace(0, 2 * np.pi, m, endpoint=False)
    p_long = a * np.sin(phi)
    p_short = b * np.sin(2 * phi)
    if vertical:
        xy = np.stack([center[0] + p_short, center[1] + p_long], axis=1)
    else:
        xy = np.stack([center[0] + p_long, center[1] + p_short], axis=1)
    return Reference(xy, speed, name=f"fig8_a{a:.2f}_b{b:.2f}_v{speed:.2f}")


def make_reference(kind, slot, speed, speed_profile=None):
    """Create a slot reference, checking feasibility at its maximum speed."""
    if speed_profile is None:
        v = SPEEDS[kind][speed] if isinstance(speed, str) else float(speed)
    else:
        v = max(s for _, s in speed_profile)
    c = SLOT_CENTERS[slot]
    if kind == "circle":
        ref = circle(center=c, radius=0.3, speed=v)
    elif kind == "figure8":
        ref = figure8(center=c, speed=v)
    else:
        raise ValueError(kind)
    ref.check_feasible()
    return ref if speed_profile is None else SpeedProfileReference(ref, speed_profile)
