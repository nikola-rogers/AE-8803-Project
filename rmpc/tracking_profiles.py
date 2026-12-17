"""Speed profiles for collecting GP-free closed-path tracking data."""

from rmpc.runners import run_tracking


def _tracking_speed_knots(slot, speeds, boost_speeds, warmup_s, block_s):
    baseline = speeds[slot]
    knots = [(0., baseline)]
    for block in range(len(speeds)):
        start = warmup_s + block * block_s
        tier = (slot + block) % len(speeds)
        if block:
            knots.extend([(start, baseline), (start + 1.5, speeds[tier])])
            baseline = speeds[tier]
        for offset in (0.25, 0.66):
            boost_start = start + offset * block_s + 2.5 * slot
            boost = boost_speeds[tier]
            knots.extend([(boost_start, baseline), (boost_start + 0.75, boost),
                          (boost_start + 4.75, boost), (boost_start + 5.5, baseline)])
    return knots


def run_speed_tracking(kind, local_sim, out_dir="."):
    import cvxopt  # Require the SQP solver used on the hardware.

    speeds, boosts, block_s = {
        "circle": ((0.07, 0.11, 0.14), (0.095, 0.135, 0.15), 40.),
        "figure8": ((0.06, 0.10, 0.13), (0.085, 0.12, 0.138), 72.),
    }[kind]
    warmup_s = 5.
    robots = [
        dict(slot=slot, kind=kind, speed=speeds[slot],
             speed_profile=_tracking_speed_knots(slot, speeds, boosts, warmup_s, block_s))
        for slot in range(len(speeds))
    ]
    cfg = dict(robots=robots, schedule=["nominal"], segment_s=len(speeds) * block_s,
               warmup_s=warmup_s, warmup_controller="nominal", settle_s=0.,
               horizon=15, delay_steps=6, backend="sqp", local_sim=local_sim,
               mpc=dict(qf_scale=1., forward_speed_max=0.18), use_barrier=True,
               # Leave room for rounding when the server converts back to wheel speeds.
               wheel_speed_margin=1e-6)
    return run_tracking(cfg, out_dir=out_dir)
