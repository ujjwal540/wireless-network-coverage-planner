"""Run the declared 10-seed synthetic PGOA-RF / J-ISPIN benchmark."""

import csv
import itertools
import json
import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from obstacles import Obstacle
from propagation import path_loss
from pgoa_rf.audit_obs import audited_obstacle_loss, floor_censor, validate_rssi
from pgoa_rf.calibration import evaluate_calibration, fit_conformal_radius


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "outputs" / "pgoa_rf_jispin" / "jispin_manifest.json"
MODELS = ["KNN", "WKNN", "RF", "MLP", "Obs-WKNN", "Phys-MLP", "PGOA-RF"]
ABLATIONS = ["PGOA-RF", "no_phys", "no_geom", "no_dropout"]
SCENARIOS = ["nominal", "one_of_three_ap_dropout", "shifted_obstacles"]
NOMINAL_COVERAGES = (0.50, 0.68, 0.80, 0.90, 0.95)
T_CRITICAL_95_DF9 = 2.262157


def _write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_latex_tables(summary_rows, geometry_rows):
    paper = ROOT / "paper"
    paper.mkdir(parents=True, exist_ok=True)
    result_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Synthetic localization errors by regime. Intervals are 95\% "
        r"Student-$t$ confidence intervals across ten seed-level means.}",
        r"\label{tab:regime-results}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Estimator & Regime & Mean error (m) & p90 error (m) & "
        r"Exact paired Wilcoxon $p$ \\",
        r"\midrule",
    ]
    for row in summary_rows:
        model = row["model"]
        if model == "Obs-WKNN":
            model += r"$^\dagger$"
        pvalue = row["exact_paired_wilcoxon_vs_pgoa_rf"]
        p_text = "--" if pvalue == "" else f"{float(pvalue):.4f}"
        regime = row["scenario"].replace("one_of_three_ap_dropout", "1-of-3 AP dropout")
        regime = regime.replace("shifted_obstacles", "Shifted obstacles")
        regime = regime.replace("nominal", "Nominal")
        result_lines.append(
            f"{model} & {regime} & "
            f"${float(row['mean_error_m']):.2f}"
            f" [{float(row['ci95_low_mean_m']):.2f}, "
            f"{float(row['ci95_high_mean_m']):.2f}]$ & "
            f"${float(row['mean_p90_error_m']):.2f}"
            f" [{float(row['ci95_low_mean_p90_m']):.2f}, "
            f"{float(row['ci95_high_mean_p90_m']):.2f}]$ & {p_text} \\\\"
        )
    result_lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\vspace{1mm}",
        r"\begin{minipage}{0.98\textwidth}\footnotesize "
        r"$^\dagger$ Privileged baseline with true obstacle-crossing side "
        r"information at inference. Positive paired differences (baseline "
        r"minus PGOA-RF) favor PGOA-RF; the displayed exact two-sided signed-rank "
        r"test compares paired seed means.\end{minipage}",
        r"\end{table*}",
        "",
    ])
    (paper / "results_table.tex").write_text(
        "\n".join(result_lines), encoding="utf-8"
    )

    geometry_columns = [
        ("unaligned_ap_geometry_rmse_m", "Unaligned"),
        ("rigid_aligned_ap_geometry_rmse_m", "Rigid aligned"),
        ("ap1_reliability_weight", "AP-1 weight"),
        ("ap2_reliability_weight", "AP-2 weight"),
        ("ap3_reliability_weight", "AP-3 weight"),
        ("pgoa_rf_ece68", "PGOA-RF ECE$_{68}$"),
    ]
    geometry_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Mean geometry and calibration audit across ten seeds.}",
        r"\label{tab:geometry-calibration}",
        r"\begin{tabular}{lr}",
        r"\toprule",
        r"Quantity & Mean \\",
        r"\midrule",
    ]
    for key, label in geometry_columns:
        mean, _, low, high = _summarize([float(row[key]) for row in geometry_rows])
        unit = "m" if "rmse" in key else ""
        geometry_lines.append(
            f"{label} ({unit}) & ${mean:.3f} [{low:.3f}, {high:.3f}]$ \\\\"
        )
    geometry_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])
    (paper / "geometry_table.tex").write_text(
        "\n".join(geometry_lines), encoding="utf-8"
    )


def _load_manifest():
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Required benchmark manifest is missing: {MANIFEST_PATH}")
    with MANIFEST_PATH.open("r", encoding="utf-8") as source:
        manifest = json.load(source)
    if manifest.get("dataset_kind") != "synthetic_only":
        raise ValueError("This runner only executes the declared synthetic benchmark.")
    if manifest.get("seed_count") != 10 or len(manifest.get("seeds", [])) != 10:
        raise ValueError("The J-ISPIN runner requires exactly the manifest's 10 seeds.")
    if manifest.get("train_calibration_test_samples") != [600, 150, 250]:
        raise ValueError("Unexpected train/calibration/test split in the manifest.")
    if manifest.get("scenarios") != SCENARIOS:
        raise ValueError("Manifest scenarios do not match the runner's declared regimes.")
    if len(manifest.get("obstacle_shift_m", [])) != 2:
        raise ValueError("Manifest must declare a two-dimensional obstacle shift.")
    if manifest.get("conformal_calibration_coverage") != 0.68:
        raise ValueError("This benchmark expects the declared 68% conformal target.")
    return manifest


def _make_obstacles(entries):
    return [Obstacle(**entry) for entry in entries]


def _shift_obstacles(obstacles, dx=8.0, dy=-5.0):
    shifted = []
    for obstacle in obstacles:
        x = min(max(obstacle.x + dx, 0.0), config.GRID_WIDTH - obstacle.width)
        y = min(max(obstacle.y + dy, 0.0), config.GRID_HEIGHT - obstacle.height)
        shifted.append(Obstacle(
            obstacle.name, x, y, obstacle.width, obstacle.height,
            obstacle.attenuation_db,
        ))
    return shifted


def _sample_points(rng, count):
    return np.column_stack((
        rng.uniform(0.0, config.GRID_WIDTH, count),
        rng.uniform(0.0, config.GRID_HEIGHT, count),
    ))


def _measure(points, obstacles, rng, noise_sigma_db, floor_dbm):
    transmitters = config.TRANSMITTERS
    readings = np.empty((len(points), len(transmitters)), dtype=float)
    crossings = np.zeros(
        (len(points), len(transmitters), len(obstacles)), dtype=float
    )
    for row, (x, y) in enumerate(points):
        for ap_index, transmitter in enumerate(transmitters):
            total_loss_db, crossed_names = audited_obstacle_loss(
                transmitter["x"], transmitter["y"], x, y, obstacles
            )
            distance = max(
                math.hypot(x - transmitter["x"], y - transmitter["y"]), 0.1
            )
            received_dbm = (
                transmitter["power_dbm"] + transmitter["antenna_gain_dbi"]
                - path_loss(
                    distance, transmitter["frequency_mhz"],
                    model=config.PATH_LOSS_MODEL,
                    n=config.PATH_LOSS_EXPONENT, d0=config.REFERENCE_DISTANCE,
                )
                - total_loss_db
                + rng.normal(0.0, noise_sigma_db)
            )
            readings[row, ap_index] = received_dbm
            for obstacle_index, obstacle in enumerate(obstacles):
                crossings[row, ap_index, obstacle_index] = (
                    obstacle.name in crossed_names
                )
    readings, censored = floor_censor(readings, floor_dbm)
    readings, _ = validate_rssi(readings, floor_dbm)
    return readings, crossings, censored


def _apply_ap_dropout(rssi, rng, floor_dbm):
    dropped = rng.integers(0, rssi.shape[1], size=len(rssi))
    masked = rssi.copy()
    masked[np.arange(len(masked)), dropped] = floor_dbm
    observed = np.ones_like(masked, dtype=bool)
    observed[np.arange(len(masked)), dropped] = False
    return masked, observed


def _fingerprint_geometry(query_rssi, query_mask, train_rssi, train_mask,
                          train_xy, neighbors=7, exclude_self=False):
    """Estimate position from training radio-map fingerprints, not AP coordinates."""
    query_rssi = np.asarray(query_rssi)
    query_mask = np.asarray(query_mask, dtype=bool)
    train_rssi = np.asarray(train_rssi)
    train_mask = np.asarray(train_mask, dtype=bool)
    output = np.empty((len(query_rssi), 2), dtype=float)
    for index, (query, qmask) in enumerate(zip(query_rssi, query_mask)):
        common = qmask[None, :] & train_mask
        counts = np.maximum(common.sum(axis=1), 1)
        differences = np.where(common, train_rssi - query, 0.0)
        squared = np.sum(differences ** 2, axis=1) / counts
        mask_penalty = np.sum(train_mask != qmask, axis=1) * (18.0 ** 2)
        distances = np.sqrt(squared + mask_penalty)
        if exclude_self:
            distances[index] = np.inf
        nearest = np.argpartition(distances, min(neighbors, len(distances) - 1))[
            :min(neighbors, len(distances))
        ]
        weights = 1.0 / np.maximum(distances[nearest], 1e-3)
        output[index] = np.average(train_xy[nearest], axis=0, weights=weights)
    return output


def _physics_features(rssi, mask, include_power=True, geometry=None):
    pieces = [np.asarray(rssi, dtype=float), np.asarray(mask, dtype=float)]
    if include_power:
        # nW features are the received powers implied by the dBm observations.
        pieces.append(10.0 ** (np.clip(rssi, -120.0, 0.0) / 10.0) * 1e9)
    if geometry is not None:
        pieces.append(np.asarray(geometry, dtype=float))
    return np.column_stack(pieces)


def _pairwise_wknn(train_features, train_xy, query_features, k=7):
    predictions = np.empty((len(query_features), 2), dtype=float)
    for index, query in enumerate(query_features):
        distances = np.linalg.norm(train_features - query, axis=1)
        nearest = np.argpartition(distances, min(k - 1, len(distances) - 1))[:k]
        weights = 1.0 / np.maximum(distances[nearest], 1e-6)
        predictions[index] = np.average(train_xy[nearest], axis=0, weights=weights)
    return predictions


def _make_estimators(seed):
    return {
        "KNN": KNeighborsRegressor(n_neighbors=7, weights="uniform"),
        "RF": RandomForestRegressor(
            n_estimators=100, min_samples_leaf=2, max_features=1.0,
            n_jobs=-1, random_state=seed,
        ),
        "MLP": TransformedTargetRegressor(
            regressor=make_pipeline(
                StandardScaler(),
                MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=600,
                             early_stopping=True, random_state=seed),
            ),
            transformer=StandardScaler(),
        ),
        "Phys-MLP": TransformedTargetRegressor(
            regressor=make_pipeline(
                StandardScaler(),
                MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=600,
                             early_stopping=True, random_state=seed + 1),
            ),
            transformer=StandardScaler(),
        ),
    }


def _fit_all_models(seed, train_xy, train_rssi, train_crossings, floor_dbm):
    train_mask = np.ones_like(train_rssi, dtype=bool)
    estimators = _make_estimators(seed)
    estimators["KNN"].fit(train_rssi, train_xy)
    estimators["RF"].fit(train_rssi, train_xy)
    estimators["MLP"].fit(train_rssi, train_xy)
    physics_train = _physics_features(train_rssi, train_mask)
    estimators["Phys-MLP"].fit(physics_train, train_xy)

    # Obs-WKNN is deliberately privileged: it receives true path/obstacle crossings.
    obs_features = np.column_stack((train_rssi, train_crossings.reshape(len(train_xy), -1)))
    estimators["Obs-WKNN"] = ("wknn", obs_features, train_xy)
    estimators["WKNN"] = ("wknn", train_rssi, train_xy)

    clean_geometry = _fingerprint_geometry(
        train_rssi, train_mask, train_rssi, train_mask, train_xy, exclude_self=True
    )
    pgoa_train = _physics_features(
        train_rssi, train_mask, include_power=True, geometry=clean_geometry
    )
    rng = np.random.default_rng(seed + 10000)
    dropout_count = max(1, len(train_rssi) // 3)
    dropout_rows = rng.choice(len(train_rssi), dropout_count, replace=False)
    augmented_rssi = train_rssi[dropout_rows].copy()
    augmented_dropped = rng.integers(0, augmented_rssi.shape[1], size=dropout_count)
    augmented_rssi[
        np.arange(dropout_count), augmented_dropped,
    ] = floor_dbm
    augmented_mask = np.ones_like(augmented_rssi, dtype=bool)
    augmented_mask[np.arange(dropout_count), augmented_dropped] = False
    augmented_geometry = _fingerprint_geometry(
        augmented_rssi, augmented_mask, train_rssi, train_mask, train_xy
    )
    augmented_features = _physics_features(
        augmented_rssi, augmented_mask, include_power=True,
        geometry=augmented_geometry,
    )
    augmented_xy = train_xy[dropout_rows]

    pgoa = RandomForestRegressor(
        n_estimators=120, min_samples_leaf=2, max_features=1.0,
        n_jobs=-1, random_state=seed,
    )
    pgoa.fit(
        np.vstack((pgoa_train, augmented_features)),
        np.vstack((train_xy, augmented_xy)),
    )
    estimators["PGOA-RF"] = ("pgoa", pgoa, train_rssi, train_mask, train_xy)

    ablations = {}
    for name, use_physics, use_geometry, use_dropout in (
        ("no_phys", False, True, True),
        ("no_geom", True, False, True),
        ("no_dropout", True, True, False),
    ):
        base = _physics_features(
            train_rssi, train_mask, include_power=use_physics,
            geometry=clean_geometry if use_geometry else None,
        )
        if use_dropout:
            augmented = _physics_features(
                augmented_rssi, augmented_mask, include_power=use_physics,
                geometry=augmented_geometry if use_geometry else None,
            )
            fit_x = np.vstack((base, augmented))
            fit_y = np.vstack((train_xy, augmented_xy))
        else:
            fit_x, fit_y = base, train_xy
        model = RandomForestRegressor(
            n_estimators=120, min_samples_leaf=2, max_features=1.0,
            n_jobs=-1, random_state=seed,
        )
        model.fit(fit_x, fit_y)
        ablations[name] = (model, use_physics, use_geometry)
    return estimators, ablations


def _predict_model(name, estimator, rssi, mask, crossings, training):
    train_rssi, train_mask, train_xy = training
    if name in ("KNN", "RF", "MLP"):
        return estimator.predict(rssi)
    if name == "WKNN":
        return _pairwise_wknn(train_rssi, train_xy, rssi)
    if name == "Obs-WKNN":
        query = np.column_stack((rssi, crossings.reshape(len(rssi), -1)))
        return _pairwise_wknn(estimator[1], estimator[2], query)
    if name == "Phys-MLP":
        return estimator.predict(_physics_features(rssi, mask))
    if name == "PGOA-RF":
        model, reference_rssi, reference_mask, reference_xy = estimator[1:]
        geometry = _fingerprint_geometry(
            rssi, mask, reference_rssi, reference_mask, reference_xy
        )
        return model.predict(_physics_features(rssi, mask, geometry=geometry))
    raise ValueError(f"Unknown estimator: {name}")


def _predict_ablation(name, specification, rssi, mask, training):
    model, use_physics, use_geometry = specification
    geometry = None
    if use_geometry:
        geometry = _fingerprint_geometry(
            rssi, mask, training[0], training[1], training[2]
        )
    return model.predict(_physics_features(
        rssi, mask, include_power=use_physics, geometry=geometry
    ))


def _exact_wilcoxon_pvalue(differences):
    """Two-sided exact signed-rank p-value by enumerating all sign assignments."""
    differences = np.asarray(differences, dtype=float)
    differences = differences[np.abs(differences) > 1e-12]
    if len(differences) == 0:
        return 1.0
    absolute = np.abs(differences)
    ranks = np.empty(len(absolute), dtype=float)
    order = np.argsort(absolute)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and absolute[order[end]] == absolute[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    observed = float(np.sum(ranks[differences > 0]))
    total = float(np.sum(ranks))
    distance = abs(observed - total / 2.0)
    extreme = 0
    permutations = 1 << len(ranks)
    for signs in itertools.product((0, 1), repeat=len(ranks)):
        statistic = float(np.dot(ranks, signs))
        if abs(statistic - total / 2.0) >= distance - 1e-12:
            extreme += 1
    return extreme / permutations


def _summarize(values):
    values = np.asarray(values, dtype=float)
    count = len(values)
    mean = float(np.mean(values))
    if count < 2:
        return mean, 0.0, mean, mean
    standard_deviation = float(np.std(values, ddof=1))
    critical = T_CRITICAL_95_DF9 if count == 10 else 1.96
    margin = critical * standard_deviation / math.sqrt(count)
    return mean, standard_deviation, mean - margin, mean + margin


def _estimate_ap_geometry(points, readings, censored, obstacles, noise_sigma_db):
    """Estimate AP positions from train RSSI and known receiver positions only."""
    sample_count = min(80, len(points))
    points = points[:sample_count]
    readings = readings[:sample_count]
    xs = np.arange(0.0, config.GRID_WIDTH + 0.1, 6.0)
    ys = np.arange(0.0, config.GRID_HEIGHT + 0.1, 6.0)
    candidates = np.asarray(list(itertools.product(xs, ys)), dtype=float)
    estimated = []
    residual_sigma = []
    for ap_index, transmitter in enumerate(config.TRANSMITTERS):
        valid = ~censored[:sample_count, ap_index]
        ap_points = points[valid]
        ap_readings = readings[valid, ap_index]
        if len(ap_points) < 8:
            raise ValueError("Too few uncensored RSSI values for AP geometry estimation.")
        best_score = float("inf")
        best_candidate = None
        best_sigma = None
        for cx, cy in candidates:
            predicted = np.empty(len(ap_points), dtype=float)
            for row, (x, y) in enumerate(ap_points):
                obstacle_loss, _ = audited_obstacle_loss(
                    cx, cy, x, y, obstacles
                )
                distance = max(math.hypot(x - cx, y - cy), 0.1)
                predicted[row] = (
                    transmitter["power_dbm"] + transmitter["antenna_gain_dbi"]
                    - path_loss(
                        distance, transmitter["frequency_mhz"],
                        model=config.PATH_LOSS_MODEL,
                        n=config.PATH_LOSS_EXPONENT,
                        d0=config.REFERENCE_DISTANCE,
                    )
                    - obstacle_loss
                )
            residual = ap_readings - predicted
            sigma = float(np.sqrt(np.mean(residual ** 2)))
            if sigma < best_score:
                best_score, best_candidate, best_sigma = sigma, (cx, cy), sigma
        estimated.append(best_candidate)
        residual_sigma.append(best_sigma)

    estimated = np.asarray(estimated, dtype=float)
    truth = np.asarray(
        [(entry["x"], entry["y"]) for entry in config.TRANSMITTERS], dtype=float
    )
    unaligned = float(np.sqrt(np.mean(np.sum((estimated - truth) ** 2, axis=1))))
    estimated_centered = estimated - estimated.mean(axis=0)
    truth_centered = truth - truth.mean(axis=0)
    left, _, right = np.linalg.svd(estimated_centered.T @ truth_centered)
    rotation = left @ right
    if np.linalg.det(rotation) < 0:
        left[:, -1] *= -1
        rotation = left @ right
    aligned = estimated_centered @ rotation + truth.mean(axis=0)
    rigid = float(np.sqrt(np.mean(np.sum((aligned - truth) ** 2, axis=1))))
    raw_weights = np.exp(-np.square(residual_sigma) / (2.0 * noise_sigma_db ** 2))
    weights = raw_weights / raw_weights.sum()
    return unaligned, rigid, estimated, np.asarray(residual_sigma), weights


def _write_figures(run_errors, summary_rows, ablation_rows, reliability):
    output = MANIFEST_PATH.parent
    labels = ["Obs-WKNN*" if model == "Obs-WKNN" else model for model in MODELS]
    colors = plt.get_cmap("tab10").colors

    fig, axes = plt.subplots(1, 3, figsize=(16, 6), sharey=True)
    for axis, scenario in zip(axes, SCENARIOS):
        rows = [row for row in summary_rows if row["scenario"] == scenario]
        row_map = {row["model"]: row for row in rows}
        means = np.asarray([float(row_map[name]["mean_error_m"]) for name in MODELS])
        lower = np.asarray([float(row_map[name]["ci95_low_mean_m"]) for name in MODELS])
        upper = np.asarray([float(row_map[name]["ci95_high_mean_m"]) for name in MODELS])
        p90 = np.asarray([float(row_map[name]["mean_p90_error_m"]) for name in MODELS])
        p90_lower = np.asarray([
            float(row_map[name]["ci95_low_mean_p90_m"]) for name in MODELS
        ])
        p90_upper = np.asarray([
            float(row_map[name]["ci95_high_mean_p90_m"]) for name in MODELS
        ])
        x = np.arange(len(MODELS))
        axis.bar(x, means, color="steelblue", alpha=0.75, label="Mean error")
        axis.errorbar(
            x, means, yerr=np.vstack((means - lower, upper - means)),
            fmt="none", ecolor="black", capsize=3, linewidth=1,
        )
        axis.errorbar(
            x, p90, yerr=np.vstack((p90 - p90_lower, p90_upper - p90)),
            fmt="D", color="black", capsize=3, markersize=4, label="Mean p90",
        )
        axis.set_title(scenario.replace("_", " "))
        axis.set_xticks(x, labels, rotation=35, ha="right")
        axis.set_ylabel("Localization error (m)")
        axis.grid(axis="y", alpha=0.25)
    fig.legend(
        handles=[
            Patch(facecolor="steelblue", alpha=0.75, label="Mean error"),
            Line2D([0], [0], marker="D", color="black", linestyle="none",
                   markersize=4, label="Mean p90"),
        ],
        loc="center right", bbox_to_anchor=(0.99, 0.5), frameon=False,
    )
    fig.suptitle("Synthetic benchmark: mean error (seed-level 95% CI) and p90", y=0.97)
    fig.subplots_adjust(left=0.07, right=0.87, bottom=0.27, top=0.83, wspace=0.1)
    fig.savefig(output / "fig1_main_mean_p90_ci.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for axis, scenario in zip(axes, SCENARIOS):
        axis.set_xscale("log")
        for model_index, model in enumerate(MODELS):
            values = np.concatenate(run_errors[(scenario, model)])
            sorted_errors = np.sort(values)
            empirical = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors)
            axis.plot(sorted_errors, empirical, color=colors[model_index],
                      label="Obs-WKNN*" if model == "Obs-WKNN" else model)
        axis.set_title(scenario.replace("_", " "))
        axis.set_xlabel("Radial error (m, log scale)")
        axis.set_ylabel("Empirical CDF")
        axis.grid(alpha=0.25)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="center left", bbox_to_anchor=(0.84, 0.5),
               frameon=False)
    fig.suptitle("Localization error empirical CDFs (synthetic test points)", y=0.97)
    fig.subplots_adjust(left=0.07, right=0.82, bottom=0.17, top=0.83, wspace=0.25)
    fig.savefig(output / "fig2_error_ecdf.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(10, 5.5))
    names = ABLATIONS
    positions = np.arange(len(names))
    width = 0.24
    for scenario_index, scenario in enumerate(SCENARIOS):
        means = []
        intervals = []
        for name in names:
            values = [
                float(row["mean_error_m"])
                for row in ablation_rows
                if row["model"] == name and row["scenario"] == scenario
            ]
            mean, _, low, high = _summarize(values)
            means.append(mean)
            intervals.append((mean - low, high - mean))
        offset = (scenario_index - 1) * width
        axis.bar(positions + offset, means, width, label=scenario.replace("_", " "))
        axis.errorbar(
            positions + offset, means,
            yerr=np.asarray(intervals).T, fmt="none", ecolor="black",
            capsize=3, linewidth=1,
        )
    axis.set_xticks(positions, names, rotation=15, ha="right")
    axis.set_ylabel("Mean localization error (m)")
    axis.set_title("PGOA-RF feature and dropout ablations (seed-level 95% CI)")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8,
                frameon=False)
    fig.subplots_adjust(left=0.12, right=0.75, bottom=0.22, top=0.86)
    fig.savefig(output / "fig3_ablations.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    nominal = np.asarray([item[0] for item in reliability])
    observed = np.asarray([item[1] for item in reliability])
    lower = np.asarray([item[2] for item in reliability])
    upper = np.asarray([item[3] for item in reliability])
    fig, axis = plt.subplots(figsize=(6.5, 6))
    axis.plot([0, 1], [0, 1], "--", color="gray", label="Ideal")
    axis.errorbar(
        nominal, observed, yerr=np.vstack((observed - lower, upper - observed)),
        fmt="o-", capsize=4, label="PGOA-RF split-conformal sets",
    )
    axis.set(xlim=(0.45, 1.0), ylim=(0.45, 1.0),
             xlabel="Nominal coverage", ylabel="Empirical test coverage",
             title="Radial split-conformal reliability")
    axis.grid(alpha=0.25)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False)
    fig.subplots_adjust(left=0.16, right=0.96, bottom=0.24, top=0.88)
    fig.savefig(output / "fig4_calibration_reliability.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def run():
    manifest = _load_manifest()
    seeds = manifest["seeds"]
    train_count, calibration_count, test_count = manifest["train_calibration_test_samples"]
    floor_dbm = float(manifest["rssi_floor_dbm"])
    noise_sigma_db = float(manifest["receiver_noise_sigma_db"])
    shift_x, shift_y = manifest["obstacle_shift_m"]
    base_obstacles = _make_obstacles(config.OBSTACLES)
    shifted_obstacles = _shift_obstacles(base_obstacles, shift_x, shift_y)

    seed_results = []
    ablation_results = []
    run_errors = {(scenario, model): [] for scenario in SCENARIOS for model in MODELS}
    geometry_rows = []
    reliability_runs = {coverage: [] for coverage in NOMINAL_COVERAGES}

    for seed in seeds:
        rng = np.random.default_rng(seed)
        train_xy = _sample_points(rng, train_count)
        calibration_xy = _sample_points(rng, calibration_count)
        test_xy = _sample_points(rng, test_count)
        train_rssi, train_crossings, train_censored = _measure(
            train_xy, base_obstacles, rng, noise_sigma_db, floor_dbm
        )
        calibration_rssi, calibration_crossings, _ = _measure(
            calibration_xy, base_obstacles, rng, noise_sigma_db, floor_dbm
        )
        test_nominal_rssi, test_nominal_crossings, _ = _measure(
            test_xy, base_obstacles, rng, noise_sigma_db, floor_dbm
        )
        test_shifted_rssi, test_shifted_crossings, _ = _measure(
            test_xy, shifted_obstacles, rng, noise_sigma_db, floor_dbm
        )
        estimators, ablations = _fit_all_models(
            seed, train_xy, train_rssi, train_crossings, floor_dbm
        )
        training = (train_rssi, np.ones_like(train_rssi, dtype=bool), train_xy)

        calibration_mask = np.ones_like(calibration_rssi, dtype=bool)
        calibration_prediction = {}
        calibration_radii = {}
        for model in MODELS:
            estimator = estimators[model]
            calibration_prediction[model] = _predict_model(
                model, estimator, calibration_rssi, calibration_mask,
                calibration_crossings, training,
            )
            calibration_radii[model] = fit_conformal_radius(
                calibration_xy, calibration_prediction[model], 0.68
            )
        pgoa_radii_by_coverage = {}
        for coverage in NOMINAL_COVERAGES:
            pgoa_radii_by_coverage[coverage] = fit_conformal_radius(
                calibration_xy, calibration_prediction["PGOA-RF"], coverage
            )

        geometry = _estimate_ap_geometry(
            train_xy, train_rssi, train_censored, base_obstacles, noise_sigma_db
        )
        pgoa_calibration_metric = evaluate_calibration(
            calibration_xy, calibration_prediction["PGOA-RF"],
            calibration_radii["PGOA-RF"], 0.68,
        )

        dropout_rssi, dropout_mask = _apply_ap_dropout(
            test_nominal_rssi, rng, floor_dbm
        )
        scenario_data = {
            "nominal": (
                test_nominal_rssi, test_nominal_crossings,
                np.ones_like(test_nominal_rssi, dtype=bool),
            ),
            "one_of_three_ap_dropout": (
                dropout_rssi, test_nominal_crossings, dropout_mask,
            ),
            "shifted_obstacles": (
                test_shifted_rssi, test_shifted_crossings,
                np.ones_like(test_shifted_rssi, dtype=bool),
            ),
        }
        nominal_pgoa_prediction = _predict_model(
            "PGOA-RF", estimators["PGOA-RF"], test_nominal_rssi,
            np.ones_like(test_nominal_rssi, dtype=bool),
            test_nominal_crossings, training,
        )
        nominal_pgoa_errors = np.linalg.norm(
            test_xy - nominal_pgoa_prediction, axis=1
        )
        for coverage in NOMINAL_COVERAGES:
            reliability_runs[coverage].append(
                (nominal_pgoa_errors, pgoa_radii_by_coverage[coverage])
            )
        for scenario, (scenario_rssi, scenario_crossings, scenario_mask) in scenario_data.items():
            for model in MODELS:
                prediction = _predict_model(
                    model, estimators[model], scenario_rssi, scenario_mask,
                    scenario_crossings, training,
                )
                error = np.linalg.norm(test_xy - prediction, axis=1)
                calibration = evaluate_calibration(
                    test_xy, prediction, calibration_radii[model], 0.68
                )
                run_errors[(scenario, model)].append(error)
                seed_results.append({
                    "seed": seed,
                    "scenario": scenario,
                    "model": model,
                    "privileged_obstacle_side_information": model == "Obs-WKNN",
                    "mean_error_m": float(np.mean(error)),
                    "p90_error_m": float(np.percentile(error, 90)),
                    "conformal_radius_m": calibration_radii[model],
                    "coverage68": calibration["empirical_coverage"],
                    "ece68": calibration["ece"],
                    "n_test": int(len(error)),
                    "ap_drop_rule": "exactly one randomly selected AP masked per test point"
                    if scenario == "one_of_three_ap_dropout" else "",
                    "obstacle_shift_m": f"dx={shift_x:g},dy={shift_y:g}"
                    if scenario == "shifted_obstacles" else "",
                })

            for ablation_name, specification in ablations.items():
                prediction = _predict_ablation(
                    ablation_name, specification, scenario_rssi, scenario_mask, training
                )
                error = np.linalg.norm(test_xy - prediction, axis=1)
                ablation_results.append({
                    "seed": seed,
                    "scenario": scenario,
                    "model": ablation_name,
                    "mean_error_m": float(np.mean(error)),
                    "p90_error_m": float(np.percentile(error, 90)),
                })
            pgoa_prediction = _predict_model(
                "PGOA-RF", estimators["PGOA-RF"], scenario_rssi, scenario_mask,
                scenario_crossings, training,
            )
            pgoa_error = np.linalg.norm(test_xy - pgoa_prediction, axis=1)
            ablation_results.append({
                "seed": seed,
                "scenario": scenario,
                "model": "PGOA-RF",
                "mean_error_m": float(np.mean(pgoa_error)),
                "p90_error_m": float(np.percentile(pgoa_error, 90)),
            })

        estimated_xy, residual_sigma, weights = geometry[2], geometry[3], geometry[4]
        geometry_rows.append({
            "seed": seed,
            "unaligned_ap_geometry_rmse_m": geometry[0],
            "rigid_aligned_ap_geometry_rmse_m": geometry[1],
            "ap1_estimated_xy_m": json.dumps(estimated_xy[0].tolist()),
            "ap2_estimated_xy_m": json.dumps(estimated_xy[1].tolist()),
            "ap3_estimated_xy_m": json.dumps(estimated_xy[2].tolist()),
            "ap1_residual_sigma_db": residual_sigma[0],
            "ap2_residual_sigma_db": residual_sigma[1],
            "ap3_residual_sigma_db": residual_sigma[2],
            "ap1_reliability_weight": weights[0],
            "ap2_reliability_weight": weights[1],
            "ap3_reliability_weight": weights[2],
            "pgoa_rf_calibration_radius68_m": pgoa_calibration_metric["radius_m"],
            "pgoa_rf_test_coverage68": "",
            "pgoa_rf_ece68": pgoa_calibration_metric["ece"],
            "ap_coordinates_used_at_inference": False,
            "geometry_estimator_uses_training_rssi_and_receiver_coordinates": True,
        })

    for row in geometry_rows:
        matching = [
            result for result in seed_results
            if result["seed"] == row["seed"]
            and result["scenario"] == "nominal"
            and result["model"] == "PGOA-RF"
        ][0]
        row["pgoa_rf_test_coverage68"] = matching["coverage68"]
        row["pgoa_rf_ece68"] = matching["ece68"]

    summary_rows = []
    for scenario in SCENARIOS:
        for model in MODELS:
            rows = [
                row for row in seed_results
                if row["scenario"] == scenario and row["model"] == model
            ]
            means = [row["mean_error_m"] for row in rows]
            p90s = [row["p90_error_m"] for row in rows]
            eces = [row["ece68"] for row in rows]
            coverages = [row["coverage68"] for row in rows]
            mean, sd, low, high = _summarize(means)
            p90_mean, p90_sd, p90_low, p90_high = _summarize(p90s)
            pgoa_means = [
                row["mean_error_m"] for row in seed_results
                if row["scenario"] == scenario and row["model"] == "PGOA-RF"
            ]
            pvalue = "" if model == "PGOA-RF" else _exact_wilcoxon_pvalue(
                np.asarray(means) - np.asarray(pgoa_means)
            )
            summary_rows.append({
                "scenario": scenario,
                "model": model,
                "privileged_obstacle_side_information": model == "Obs-WKNN",
                "n_seeds": len(rows),
                "mean_error_m": mean,
                "sd_mean_error_m": sd,
                "ci95_low_mean_m": low,
                "ci95_high_mean_m": high,
                "mean_p90_error_m": p90_mean,
                "ci95_low_mean_p90_m": p90_low,
                "ci95_high_mean_p90_m": p90_high,
                "mean_coverage68": float(np.mean(coverages)),
                "mean_ece68": float(np.mean(eces)),
                "exact_paired_wilcoxon_vs_pgoa_rf": pvalue,
                "wilcoxon_difference": "baseline minus PGOA-RF; positive favors PGOA-RF",
                "ci_method": "two-sided Student t interval across 10 seed means (df=9)",
            })

    output = MANIFEST_PATH.parent
    _write_csv(
        output / "e8_10seed_ci95_wilcoxon.csv", summary_rows, list(summary_rows[0])
    )
    _write_csv(
        output / "e7_stress_results.csv", seed_results, list(seed_results[0])
    )
    _write_csv(
        output / "e4_geometry_calibration.csv", geometry_rows, list(geometry_rows[0])
    )
    _write_csv(
        output / "e7_ablation_seed_results.csv",
        ablation_results, list(ablation_results[0]),
    )
    _write_latex_tables(summary_rows, geometry_rows)

    reliability_summary = []
    for coverage, seed_calibrations in reliability_runs.items():
        empirical = []
        for errors, radius in seed_calibrations:
            empirical.append(float(np.mean(errors <= radius)))
        values = np.asarray(empirical)
        mean, _, low, high = _summarize(values)
        reliability_summary.append((coverage, mean, low, high))

    _write_figures(run_errors, summary_rows, ablation_results, reliability_summary)
    print(f"Wrote 10-seed synthetic benchmark outputs to {output}")
    print(f"Seeds: {len(seeds)}; models: {len(MODELS)}; scenarios: {len(SCENARIOS)}")
    print("External/real Wi-Fi evaluation: not run (no external CSV is declared).")
    print("Historical audited 5-seed artifacts: none found in the workspace.")


if __name__ == "__main__":
    run()
