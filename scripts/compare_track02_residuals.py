"""Train and compare six NN residual models on held-out laps of track_02.

Run from the repository root with python -m scripts.compare_track02_residuals.
Add --exclude-repeated-poses to omit samples affected by shared stale frames.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from rmpc.data import build_dataset, find_runs, load_run
from rmpc.residual import NNResidual, load_residual


TRACK = "data/real/20261211_track_02"
MODELS = Path("models/20261211_track_02_residual_comparison")
REPORT = Path("report/20261211_track_02/residual_comparison")
LABELS = {
    "all_excitation": "All excitation + track_02",
    "path_excitation": "Circle/figure-eight excitation + track_02",
    "track_only": "Track_02 only",
}
DELAYS = (4, 6)
HISTORY = 6
SCALE = np.array([1000, 1000, 1])
COMPONENTS = ("Forward (mm/s)", "Lateral (mm/s)", "Yaw (rad/s)")


def split_track(run, meta):
    """Hold out the second lap of each of the three blocks for each robot."""
    cfg = run["config"]
    steps, robots = meta["step"], meta["robot"]
    warmup = int(cfg["warmup_s"] / cfg["dt"])
    segment_lengths = np.asarray(cfg["seg_len"])[robots]
    block = (steps - warmup) // segment_lengths
    block_start = warmup + block * segment_lengths
    test_start = block_start + segment_lengths // 2
    block_end = block_start + segment_lengths
    settled = (block >= 0) & (block < len(cfg["schedule_run"])) & ~run["transient"][steps, robots]
    # Keep pose differences and the full command history inside each split.
    margin = max(DELAYS) + HISTORY
    train = settled & (steps >= block_start + margin) & (steps + 1 < test_start)
    test = settled & (steps >= test_start + margin) & (steps + 1 < block_end)
    return train, test, block


def fit_variant(job):
    name, lag, z, y, output = job
    print(f"Training {name}, {lag} steps, {len(z):,} samples", flush=True)
    model = NNResidual.fit(z, y, hidden=(32, 32), seed=0)
    model.delay_steps = lag
    model.command_history = HISTORY
    path = output / f"{name}_lag{lag}.npz"
    model.save(path)
    print(f"Saved {path}", flush=True)
    return name, lag, path, len(z)


def metrics(actual, predicted):
    error = predicted - actual
    rmse = np.sqrt(np.mean(error**2, axis=0)) * SCALE
    r2 = 1 - np.sum(error**2, axis=0) / np.sum((actual - actual.mean(axis=0))**2, axis=0)
    return rmse, r2


def steps_affected_by_repeated_poses(run):
    """Mark rows whose input or target velocity spans a stale or catch-up frame."""
    poses = run["poses"]
    repeated = np.flatnonzero(np.all(poses[1:] == poses[:-1], axis=(1, 2)))
    bad_transition = np.zeros(len(poses), dtype=bool)
    bad_transition[repeated] = True
    bad_transition[repeated + 1] = True
    return bad_transition | np.r_[False, bad_transition[:-1]]


def make_plot(lag, actual, predictions, figure8, output, filtered):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(11, 9), sharex="row", sharey="row", layout="constrained")
    title = f"Track 02 figure-eight · Predicted vs. measured residual · {lag}-step lag"
    if filtered:
        title += "\nSamples affected by repeated pose frames excluded"
    fig.suptitle(title, fontsize=14)
    for j, name in enumerate(LABELS):
        predicted = predictions[name][figure8] * SCALE
        axes[0, j].set_title(LABELS[name].replace(" + ", "\n+ "), fontsize=9)
        for i, ax in enumerate(axes[:, j]):
            target = actual[figure8, i] * SCALE[i]
            bound = max(np.max(np.abs(target)), *(np.max(np.abs(predictions[n][figure8, i] * SCALE[i])) for n in LABELS)) * 1.05
            ax.plot([-bound, bound], [-bound, bound], color="0.55", linestyle="--", linewidth=0.9)
            ax.scatter(target, predicted[:, i], s=5, alpha=0.24, color="#1f5fbf", linewidths=0)
            ax.set(xlim=(-bound, bound), ylim=(-bound, bound), aspect="equal")
            if j == 0:
                ax.set_ylabel(COMPONENTS[i])
            rmse = np.sqrt(np.mean((predicted[:, i] - target)**2))
            ax.text(0.05, 0.95, f"RMSE {rmse:.3g}", transform=ax.transAxes, va="top", fontsize=9)
    fig.supxlabel("Measured residual")
    fig.supylabel("Predicted residual")
    fig.savefig(output / f"figure8_predicted_vs_measured_lag{lag}.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--exclude-repeated-poses", action="store_true")
    args = parser.parse_args()
    model_output = MODELS
    report_output = REPORT
    if args.exclude_repeated_poses:
        model_output = MODELS.with_name(MODELS.name + "_pose_filtered")
        report_output = REPORT.with_name(REPORT.name + "_pose_filtered")
    model_output.mkdir(parents=True, exist_ok=True)
    report_output.mkdir(parents=True, exist_ok=True)

    track = load_run(TRACK)
    paths = find_runs("data/real/*excitation*")
    excitation = [load_run(path) for path in paths]
    path_runs = [i for i, run in enumerate(excitation) if run["config"].get("robots")
                 and all(robot["kind"] in {"circle", "figure8"} for robot in run["config"]["robots"])]
    print("All excitation:", ", ".join(paths), flush=True)
    print("Path excitation:", ", ".join(paths[i] for i in path_runs), flush=True)

    jobs = []
    lag_data = {}
    runs = [track, *excitation]
    datasets = [build_dataset(runs, dt_tol=0.25, delay_steps=lag,
                              command_history=HISTORY) for lag in DELAYS]
    keys = [np.rec.fromarrays([meta[key] for key in ("run", "step", "robot")])
            for _, _, meta in datasets]
    _, *common_rows = np.intersect1d(*keys, assume_unique=True, return_indices=True)
    if args.exclude_repeated_poses:
        _, _, meta = datasets[0]
        run_ids, steps = (meta[key][common_rows[0]] for key in ("run", "step"))
        keep = np.ones(len(steps), dtype=bool)
        for run_id, run in enumerate(runs):
            rows = run_ids == run_id
            affected = steps_affected_by_repeated_poses(run)
            keep[rows] = ~affected[steps[rows]]
            print(f"{run['name']}: excluded {np.count_nonzero(rows & ~keep):,} affected rows", flush=True)
        common_rows = [rows[keep] for rows in common_rows]
    for lag, (z, y, meta), common in zip(DELAYS, datasets, common_rows):
        z, y = z[common], y[common]
        meta = {key: values[common] for key, values in meta.items()}
        tracking = meta["run"] == 0
        track_meta = {key: value[tracking] for key, value in meta.items()}
        train, test, block = split_track(track, track_meta)
        track_train = np.flatnonzero(tracking)[train]
        track_test = np.flatnonzero(tracking)[test]
        for name, excitation_rows in (
            ("all_excitation", ~tracking),
            ("path_excitation", np.isin(meta["run"], np.array(path_runs) + 1)),
            ("track_only", np.zeros(len(z), dtype=bool)),
        ):
            rows = np.r_[track_train, np.flatnonzero(excitation_rows)]
            assert not np.intersect1d(rows, track_test).size
            jobs.append((name, lag, z[rows], y[rows], model_output))
        lag_data[lag] = (z[track_test], y[track_test], track_meta["robot"][test], track_meta["step"][test], block[test])
        print(f"Lag {lag}: {len(track_train):,} track training samples, {len(track_test):,} held-out samples", flush=True)

    for index in (2, 3, 4):
        np.testing.assert_array_equal(lag_data[4][index], lag_data[6][index])
    # Residual targets depend on the aligned command. Adding back the nominal
    # forward and yaw contributions must recover the same observed motion.
    measured = []
    for lag in DELAYS:
        z, actual, *_ = lag_data[lag]
        velocity = actual.copy()
        velocity[:, (0, 2)] += z[:, 2:4]
        measured.append(velocity)
    np.testing.assert_allclose(measured[0], measured[1], atol=1e-12)

    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        models = {(name, lag): (path, n) for name, lag, path, n in pool.map(fit_variant, jobs)}

    summary = []
    columns = ["group", "lag", "model", "n_train", "n_test", "forward_rmse_mm_s",
               "lateral_rmse_mm_s", "yaw_rmse_rad_s", "forward_r2", "lateral_r2", "yaw_r2"]
    with (report_output / "heldout_predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["robot", "step", "time_s", "controller_block", "lag_steps", "model",
                         "actual_forward_mm_s", "actual_lateral_mm_s", "actual_yaw_rad_s",
                         "pred_forward_mm_s", "pred_lateral_mm_s", "pred_yaw_rad_s"])
        for lag in DELAYS:
            z, actual, robot, step, block = lag_data[lag]
            predictions = {"nominal": np.zeros_like(actual)}
            counts = {"nominal": 0}
            if lag == 6:
                original = load_residual("models/queue_history6_20261210_excitation/nn.npz")
                predictions["deployed_nn"] = original.mean(z)
                counts["deployed_nn"] = ""
            for name in LABELS:
                path, counts[name] = models[name, lag]
                trained = load_residual(path)
                assert trained.delay_steps == lag and trained.command_history == HISTORY
                predictions[name] = trained.mean(z)
            groups = {
                "all_robots": np.ones(len(robot), dtype=bool),
                "circle_mid": robot == 0,
                "circle_fast": robot == 1,
                "figure8": robot == 2,
                "figure8_nominal_blocks": (robot == 2) & (block != 1),
                "figure8_nn_block": (robot == 2) & (block == 1),
            }
            for name, predicted in predictions.items():
                assert np.isfinite(predicted).all()
                for group, mask in groups.items():
                    rmse, r2 = metrics(actual[mask], predicted[mask])
                    summary.append([group, lag, name, counts[name], int(mask.sum()), *rmse, *r2])
                for i, k, b, target, prediction in zip(robot, step, block, actual * SCALE, predicted * SCALE):
                    writer.writerow([i, k, f"{k * track['config']['dt']:.3f}", b, lag, name,
                                     *(f"{v:.8f}" for v in (*target, *prediction))])
            make_plot(lag, actual, predictions, robot == 2, report_output, args.exclude_repeated_poses)
    with (report_output / "metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(summary)

    print("\nGroup / lag / model / training samples / test samples / forward, lateral, yaw RMSE")
    for group, lag, name, n_train, n_test, *results in summary:
        if group in {"all_robots", "figure8", "figure8_nn_block"}:
            print(group, lag, name, n_train, n_test, *(f"{r:.4f}" for r in results[:3]))


if __name__ == "__main__":
    main()
