"""Depth-structure validation for displacement and rotation metrics.

The observables are tested independently:

* displacement: is the mean profile systematically modulated by layer?
* rotation: is peak-to-trough layer variation practically below 3%?
* angle concentration: does the distribution of rotation vary by layer?
* Procrustes residual: is non-rigid mismatch modulated by layer?
"""

from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np

from metrics.common import _iter_result_jsons, _split_label


STATS_DIR = "results/stats/depth_structure"
PLOTS_DIR = "results/plots/stats/depth_structure"
VALIDATION_PATH = os.path.join(STATS_DIR, "validation.json")
N_RESAMPLES = 2_000
SEED = 20260716
ROTATION_EQUIVALENCE_BOUND = 0.03
PEAK_METRICS = (
    "relative_displacement",
    "procrustes_residual",
    "angle_concentration",
)

METRICS = {
    "relative_displacement": {
        "results_dir": "results/relative_displacement",
        "json_name": "relative_displacement.json",
        "kind": "per_token",
        "label": "Relative displacement",
        "test": "layer_modulation",
    },
    "rotation_magnitude": {
        "results_dir": "results/rotation_magnitude",
        "json_name": "rotation_magnitude.json",
        "kind": "scalar",
        "label": "Rotation magnitude",
        "test": "practical_equivalence",
    },
    "procrustes_residual": {
        "results_dir": "results/procrustes_distance",
        "json_name": "procrustes_distance.json",
        "kind": "per_token",
        "label": "Procrustes residual",
        "test": "layer_modulation",
    },
    "angle_concentration": {
        "results_dir": "results/angle_stats",
        "json_name": "angle_stats.json",
        "kind": "nested",
        "nested_key": "angle_concentration",
        "label": "Rotation angle concentration",
        "test": "layer_modulation",
    },
}


def _sample_curve(
    values, kind: str, nested_key: str | None = None
) -> np.ndarray | None:
    if kind == "nested":
        values = values.get(nested_key, [])
    if kind == "per_token":
        curve = [
            float(np.mean(layer_values))
            for layer_values in values
            if len(layer_values) > 0
        ]
    else:
        curve = [float(value) for value in values]
    array = np.asarray(curve, dtype=float)
    if array.size < 3 or not np.isfinite(array).all():
        return None
    return array


def load_metric_matrices(config: dict) -> dict:
    """Load model/phase/condition matrices shaped [prompts, layers]."""
    by_model: dict = defaultdict(lambda: defaultdict(dict))
    for task, label, raw in _iter_result_jsons(
        config["results_dir"], config["json_name"]
    ):
        model, condition = _split_label(label, task)
        condition_key = f"{task}:{condition}"
        for phase in ("input", "generation"):
            curves = []
            for values in raw.get(phase, {}).values():
                curve = _sample_curve(
                    values, config["kind"], config.get("nested_key")
                )
                if curve is not None:
                    curves.append(curve)
            if len(curves) < 4:
                continue
            n_layers = min(len(curve) for curve in curves)
            by_model[model][phase][condition_key] = np.stack([
                curve[:n_layers] for curve in curves
            ])
    return {
        model: {phase: dict(conditions) for phase, conditions in phases.items()}
        for model, phases in by_model.items()
    }


def _align_conditions(conditions: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    eligible = {
        name: matrix
        for name, matrix in conditions.items()
        if matrix.shape[0] >= 4 and matrix.shape[1] >= 3
    }
    if not eligible:
        return {}
    n_layers = min(matrix.shape[1] for matrix in eligible.values())
    return {name: matrix[:, :n_layers] for name, matrix in eligible.items()}


def _equal_condition_profile(conditions: dict[str, np.ndarray]) -> np.ndarray:
    return np.mean(
        np.stack([matrix.mean(axis=0) for matrix in conditions.values()]),
        axis=0,
    )


def displacement_modulation(profile: np.ndarray) -> float:
    """Dimensionless layer modulation: SD across layers divided by mean."""
    mean = float(np.mean(profile))
    if abs(mean) <= np.finfo(float).eps:
        return float("nan")
    return float(np.std(profile) / abs(mean))


def rotation_variation(profile: np.ndarray) -> float:
    """Dimensionless peak-to-trough variation relative to the layer mean."""
    mean = float(np.mean(profile))
    if abs(mean) <= np.finfo(float).eps:
        return float("nan")
    return float((np.max(profile) - np.min(profile)) / abs(mean))


def middle_slowdown(profile: np.ndarray) -> float:
    """Relative reduction in the middle third versus the two outer thirds."""
    mean = float(np.mean(profile))
    if abs(mean) <= np.finfo(float).eps:
        return float("nan")
    depth = np.arange(len(profile)) / (len(profile) - 1)
    early = float(np.mean(profile[depth < 1 / 3]))
    middle = float(np.mean(profile[(depth >= 1 / 3) & (depth < 2 / 3)]))
    late = float(np.mean(profile[depth >= 2 / 3]))
    return float(((early + late) / 2 - middle) / abs(mean))


def _hierarchical_bootstrap(
    conditions: dict[str, np.ndarray],
    statistic: Callable[[np.ndarray], float],
    *,
    n_resamples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    names = sorted(conditions)
    draws = np.empty(n_resamples)
    for index in range(n_resamples):
        selected = rng.choice(names, size=len(names), replace=True)
        profiles = []
        for name in selected:
            matrix = conditions[name]
            prompt_indices = rng.integers(0, matrix.shape[0], size=matrix.shape[0])
            profiles.append(matrix[prompt_indices].mean(axis=0))
        draws[index] = statistic(np.mean(np.stack(profiles), axis=0))
    return draws


def _permutation_null(
    conditions: dict[str, np.ndarray],
    statistic: Callable[[np.ndarray], float],
    *,
    n_resamples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Destroy common layer order while preserving every prompt's values."""
    draws = np.empty(n_resamples)
    for index in range(n_resamples):
        profiles = []
        for matrix in conditions.values():
            order = np.argsort(rng.random(matrix.shape), axis=1)
            permuted = np.take_along_axis(matrix, order, axis=1)
            profiles.append(permuted.mean(axis=0))
        draws[index] = statistic(np.mean(np.stack(profiles), axis=0))
    return draws


def _holm_adjust(p_values: list[float]) -> list[float]:
    adjusted = [float("nan")] * len(p_values)
    finite = sorted(
        ((index, value) for index, value in enumerate(p_values) if np.isfinite(value)),
        key=lambda item: item[1],
    )
    running = 0.0
    count = len(finite)
    for rank, (index, value) in enumerate(finite):
        running = max(running, min(1.0, (count - rank) * value))
        adjusted[index] = running
    return adjusted


def _base_counts(conditions: dict[str, np.ndarray]) -> dict:
    return {
        "n_samples": int(sum(matrix.shape[0] for matrix in conditions.values())),
        "n_conditions": len(conditions),
        "n_layers": int(next(iter(conditions.values())).shape[1]),
    }


def _depth_region(depth: float) -> str:
    if depth < 1 / 3:
        return "early"
    if depth < 2 / 3:
        return "middle"
    return "late"


def _bootstrap_peak_depths(
    conditions: dict[str, np.ndarray],
    *,
    n_resamples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    names = sorted(conditions)
    n_layers = next(iter(conditions.values())).shape[1]
    depths = np.empty(n_resamples)
    for index in range(n_resamples):
        selected = rng.choice(names, size=len(names), replace=True)
        profiles = []
        for name in selected:
            matrix = conditions[name]
            prompt_indices = rng.integers(0, matrix.shape[0], size=matrix.shape[0])
            profiles.append(matrix[prompt_indices].mean(axis=0))
        peak = int(np.argmax(np.mean(np.stack(profiles), axis=0)))
        depths[index] = peak / (n_layers - 1)
    return depths


def compute_peak_analysis(
    metric_matrices: dict[str, dict],
    *,
    n_resamples: int,
    seed: int,
) -> list[dict]:
    """Locate the dominant layer-transition peak with bootstrap uncertainty."""
    results = []
    for metric_index, metric in enumerate(PEAK_METRICS):
        for model_index, model in enumerate(sorted(metric_matrices.get(metric, {}))):
            phases = metric_matrices[metric][model]
            for phase_index, phase in enumerate(("input", "generation")):
                conditions = _align_conditions(phases.get(phase, {}))
                if not conditions:
                    continue
                profile = _equal_condition_profile(conditions)
                peak_index = int(np.argmax(profile))
                n_layers = len(profile)
                peak_depth = peak_index / (n_layers - 1)
                draws = _bootstrap_peak_depths(
                    conditions,
                    n_resamples=n_resamples,
                    rng=np.random.default_rng(
                        seed + 50_000 + 10_000 * metric_index
                        + 100 * model_index + phase_index
                    ),
                )
                low, high = np.quantile(draws, [0.025, 0.975])
                probabilities = {
                    region: float(np.mean([_depth_region(value) == region for value in draws]))
                    for region in ("early", "middle", "late")
                }
                results.append({
                    "metric": metric,
                    "model": model,
                    "phase": phase,
                    "peak_transition": peak_index,
                    "normalized_peak_depth": float(peak_depth),
                    "ci95": [float(low), float(high)],
                    "dominant_region": max(probabilities, key=probabilities.get),
                    "region_probabilities": probabilities,
                    "peak_within_one_layer_probability": float(
                        np.mean(np.abs(draws - peak_depth) <= 1 / (n_layers - 1))
                    ),
                    **_base_counts(conditions),
                })
    return results


def compute_middle_slowdown(
    metric_matrices: dict[str, dict],
    *,
    n_resamples: int,
    seed: int,
) -> dict:
    """Test whether relative displacement is lower in the middle third."""
    rows = []
    displacement = metric_matrices.get("relative_displacement", {})
    for model_index, model in enumerate(sorted(displacement)):
        phases = displacement[model]
        for phase_index, phase in enumerate(("input", "generation")):
            all_conditions = phases.get(phase, {})
            tasks = sorted(name.split(":", 1)[0] for name in all_conditions)
            for task_index, task in enumerate(dict.fromkeys(tasks)):
                conditions = _align_conditions({
                    name: matrix
                    for name, matrix in all_conditions.items()
                    if name.startswith(f"{task}:")
                })
                if not conditions:
                    continue
                rng = np.random.default_rng(
                    seed + 80_000 + 1_000 * model_index
                    + 100 * phase_index + task_index
                )
                profile = _equal_condition_profile(conditions)
                effect = middle_slowdown(profile)
                bootstrap = _hierarchical_bootstrap(
                    conditions,
                    middle_slowdown,
                    n_resamples=n_resamples,
                    rng=rng,
                )
                null = _permutation_null(
                    conditions,
                    middle_slowdown,
                    n_resamples=n_resamples,
                    rng=rng,
                )
                low, high = np.quantile(bootstrap, [0.025, 0.975])
                p_value = (1 + np.count_nonzero(null >= effect)) / (
                    n_resamples + 1
                )
                rows.append({
                    "model": model,
                    "phase": phase,
                    "task": task,
                    "effect": effect,
                    "ci95": [float(low), float(high)],
                    "null_median": float(np.median(null)),
                    "p": float(p_value),
                    **_base_counts(conditions),
                })

    adjusted = _holm_adjust([row["p"] for row in rows])
    for row, p_holm in zip(rows, adjusted):
        row["p_holm"] = p_holm
        row["passes"] = bool(p_holm < 0.05 and row["ci95"][0] > 0)

    summary = {}
    for task in sorted({row["task"] for row in rows}):
        summary[task] = {}
        for phase in ("input", "generation"):
            selected = [
                row for row in rows
                if row["task"] == task and row["phase"] == phase
            ]
            if selected:
                effects = [row["effect"] for row in selected]
                summary[task][phase] = {
                    "median_effect": float(np.median(effects)),
                    "model_range": [float(np.min(effects)), float(np.max(effects))],
                    "passed_models": int(sum(row["passes"] for row in selected)),
                    "n_models": len(selected),
                    "max_p_holm": float(max(row["p_holm"] for row in selected)),
                }
    return {
        "definition": (
            "(mean(early, late) - middle) / overall mean; "
            "positive values indicate middle-layer slowdown"
        ),
        "regions": "normalized depth thirds",
        "multiplicity": "Holm correction across all model-task-phase comparisons",
        "results": rows,
        "summary": summary,
    }


def compute_depth_validation(
    metric_matrices: dict[str, dict],
    *,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
    rotation_bound: float = ROTATION_EQUIVALENCE_BOUND,
) -> dict:
    """Run independent displacement-structure and rotation-equivalence tests."""
    if n_resamples < 100:
        raise ValueError("n_resamples must be at least 100")
    if not 0 < rotation_bound < 1:
        raise ValueError("rotation_bound must be between zero and one")

    rows = []
    for metric_index, metric in enumerate(METRICS):
        for model_index, model in enumerate(sorted(metric_matrices.get(metric, {}))):
            phases = metric_matrices[metric][model]
            for phase_index, phase in enumerate(("input", "generation")):
                conditions = _align_conditions(phases.get(phase, {}))
                if not conditions:
                    continue
                rng = np.random.default_rng(
                    seed + 10_000 * metric_index + 100 * model_index + phase_index
                )
                profile = _equal_condition_profile(conditions)

                if METRICS[metric]["test"] == "layer_modulation":
                    effect = displacement_modulation(profile)
                    bootstrap = _hierarchical_bootstrap(
                        conditions,
                        displacement_modulation,
                        n_resamples=n_resamples,
                        rng=rng,
                    )
                    null = _permutation_null(
                        conditions,
                        displacement_modulation,
                        n_resamples=n_resamples,
                        rng=rng,
                    )
                    low, high = np.quantile(bootstrap, [0.025, 0.975])
                    p_value = (1 + np.count_nonzero(null >= effect)) / (
                        n_resamples + 1
                    )
                    row = {
                        "metric": metric,
                        "test": "layer_modulation",
                        "model": model,
                        "phase": phase,
                        "effect": effect,
                        "ci95": [float(low), float(high)],
                        "null_median": float(np.median(null)),
                        "null_ci95": [
                            float(value) for value in np.quantile(null, [0.025, 0.975])
                        ],
                        "p": float(p_value),
                        **_base_counts(conditions),
                    }
                else:
                    effect = rotation_variation(profile)
                    bootstrap = _hierarchical_bootstrap(
                        conditions,
                        rotation_variation,
                        n_resamples=n_resamples,
                        rng=rng,
                    )
                    low, high = np.quantile(bootstrap, [0.025, 0.975])
                    upper95 = float(np.quantile(bootstrap, 0.95))
                    p_value = (1 + np.count_nonzero(bootstrap >= rotation_bound)) / (
                        n_resamples + 1
                    )
                    row = {
                        "metric": metric,
                        "test": "practical_equivalence",
                        "model": model,
                        "phase": phase,
                        "effect": effect,
                        "ci95": [float(low), float(high)],
                        "upper95": upper95,
                        "equivalence_bound": rotation_bound,
                        "p": float(p_value),
                        **_base_counts(conditions),
                    }
                rows.append(row)

    # Each reported observable is a separate, predeclared multiplicity family.
    for metric in METRICS:
        family = [row for row in rows if row["metric"] == metric]
        adjusted = _holm_adjust([row["p"] for row in family])
        for row, p_holm in zip(family, adjusted):
            row["p_holm"] = p_holm
            if METRICS[metric]["test"] == "layer_modulation":
                row["passes"] = bool(p_holm < 0.05)
            else:
                row["passes"] = bool(
                    p_holm < 0.05 and row["upper95"] < rotation_bound
                )

    benchmark = {}
    for metric in METRICS:
        benchmark[metric] = {}
        for phase in ("input", "generation"):
            selected = [
                row for row in rows
                if row["metric"] == metric and row["phase"] == phase
            ]
            if selected:
                effects = [row["effect"] for row in selected]
                benchmark[metric][phase] = {
                    "median_effect": float(np.median(effects)),
                    "model_range": [float(np.min(effects)), float(np.max(effects))],
                    "passed_models": int(sum(row["passes"] for row in selected)),
                    "n_models": len(selected),
                    "max_p_holm": float(max(row["p_holm"] for row in selected)),
                }

    return {
        "analysis": "depth_structure_validation",
        "unit_of_replication": "prompt/sample",
        "models_are_fixed_benchmarks": True,
        "conditions_are_equally_weighted": True,
        "resamples": n_resamples,
        "seed": seed,
        "rotation_equivalence_bound": rotation_bound,
        "multiplicity": "Holm correction within each metric family",
        "results": rows,
        "benchmark_summary": benchmark,
        "dominant_peaks": compute_peak_analysis(
            metric_matrices, n_resamples=n_resamples, seed=seed
        ),
        "middle_slowdown": compute_middle_slowdown(
            metric_matrices, n_resamples=n_resamples, seed=seed
        ),
    }


def compute_validation(
    *, n_resamples: int = N_RESAMPLES, seed: int = SEED
) -> dict | None:
    matrices = {}
    for metric, config in METRICS.items():
        if os.path.isdir(config["results_dir"]):
            loaded = load_metric_matrices(config)
            if loaded:
                matrices[metric] = loaded
    if not matrices:
        return None
    return compute_depth_validation(
        matrices, n_resamples=n_resamples, seed=seed
    )


def _write_tables(validation: dict) -> None:
    os.makedirs(STATS_DIR, exist_ok=True)
    fields = [
        "metric", "test", "model", "phase", "effect", "ci_low", "ci_high",
        "p_holm", "passes", "n_samples", "n_conditions", "n_layers",
    ]
    with open(
        os.path.join(STATS_DIR, "depth_structure_table.csv"), "w", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in validation["results"]:
            writer.writerow({
                **{key: row.get(key) for key in fields},
                "ci_low": row["ci95"][0],
                "ci_high": row["ci95"][1],
            })

    with open(os.path.join(STATS_DIR, "depth_structure_table.tex"), "w") as handle:
        handle.write("\\begin{tabular}{lllrrr}\n")
        handle.write("Metric & Model & Phase & Effect [95\\% interval] & $p_{Holm}$ & Pass \\\\\n")
        handle.write("\\hline\n")
        for row in validation["results"]:
            low, high = row["ci95"]
            model = row["model"].replace("_", "\\_")
            handle.write(
                f"{row['metric'].replace('_', ' ')} & {model} & {row['phase']} & "
                f"{100 * row['effect']:.2f}\\% "
                f"[{100 * low:.2f}, {100 * high:.2f}] & "
                f"{row['p_holm']:.3g} & {'yes' if row['passes'] else 'no'} \\\\\n"
            )
        handle.write("\\end{tabular}\n")

    summary_fields = [
        "metric", "phase", "median_effect", "range_low", "range_high",
        "passed_models", "n_models", "max_p_holm",
    ]
    summary_rows = []
    for metric in METRICS:
        for phase in ("input", "generation"):
            item = validation["benchmark_summary"].get(metric, {}).get(phase)
            if item:
                summary_rows.append({
                    "metric": metric,
                    "phase": phase,
                    "median_effect": item["median_effect"],
                    "range_low": item["model_range"][0],
                    "range_high": item["model_range"][1],
                    "passed_models": item["passed_models"],
                    "n_models": item["n_models"],
                    "max_p_holm": item["max_p_holm"],
                })
    with open(
        os.path.join(STATS_DIR, "benchmark_summary_table.csv"), "w", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary_rows)
    with open(
        os.path.join(STATS_DIR, "benchmark_summary_table.tex"), "w"
    ) as handle:
        handle.write("\\begin{tabular}{llrrr}\n")
        handle.write(
            "Observable & Phase & Median [model range] & Pass & "
            "$\\max p_{Holm}$ \\\\\n"
        )
        handle.write("\\hline\n")
        for row in summary_rows:
            label = METRICS[row["metric"]]["label"]
            handle.write(
                f"{label} & {row['phase']} & "
                f"{100 * row['median_effect']:.2f}\\% "
                f"[{100 * row['range_low']:.2f}, "
                f"{100 * row['range_high']:.2f}] & "
                f"{row['passed_models']}/{row['n_models']} & "
                f"{row['max_p_holm']:.3g} \\\\\n"
            )
        handle.write("\\end{tabular}\n")

    peak_fields = [
        "metric", "model", "phase", "peak_transition",
        "normalized_peak_depth", "ci_low", "ci_high", "dominant_region",
        "early_probability", "middle_probability", "late_probability",
        "peak_within_one_layer_probability",
    ]
    with open(
        os.path.join(STATS_DIR, "dominant_peak_table.csv"), "w", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=peak_fields)
        writer.writeheader()
        for row in validation["dominant_peaks"]:
            writer.writerow({
                **{key: row.get(key) for key in peak_fields},
                "ci_low": row["ci95"][0],
                "ci_high": row["ci95"][1],
                "early_probability": row["region_probabilities"]["early"],
                "middle_probability": row["region_probabilities"]["middle"],
                "late_probability": row["region_probabilities"]["late"],
            })

    peak_summary = []
    for metric in PEAK_METRICS:
        for phase in ("input", "generation"):
            selected = [
                row for row in validation["dominant_peaks"]
                if row["metric"] == metric and row["phase"] == phase
            ]
            if not selected:
                continue
            depths = [row["normalized_peak_depth"] for row in selected]
            counts = {
                region: sum(row["dominant_region"] == region for row in selected)
                for region in ("early", "middle", "late")
            }
            peak_summary.append((metric, phase, depths, counts))
    with open(
        os.path.join(STATS_DIR, "peak_summary_table.tex"), "w"
    ) as handle:
        handle.write("\\begin{tabular}{llrrr}\n")
        handle.write(
            "Observable & Phase & Median peak depth [range] & "
            "Early/Middle/Late & Models \\\\\n"
        )
        handle.write("\\hline\n")
        for metric, phase, depths, counts in peak_summary:
            handle.write(
                f"{METRICS[metric]['label']} & {phase} & "
                f"{np.median(depths):.2f} "
                f"[{np.min(depths):.2f}, {np.max(depths):.2f}] & "
                f"{counts['early']}/{counts['middle']}/{counts['late']} & "
                f"{len(depths)} \\\\\n"
            )
        handle.write("\\end{tabular}\n")

    peak_lookup = {
        (row["model"], row["metric"], row["phase"]): row
        for row in validation["dominant_peaks"]
    }
    models = sorted({row["model"] for row in validation["dominant_peaks"]})
    with open(
        os.path.join(STATS_DIR, "dominant_peak_by_model_table.tex"), "w"
    ) as handle:
        handle.write("\\begin{tabular}{lrrrrrr}\n")
        handle.write(
            "Model & \\multicolumn{2}{c}{Relative displacement} & "
            "\\multicolumn{2}{c}{Procrustes residual} & "
            "\\multicolumn{2}{c}{Angle concentration} \\\\\n"
        )
        handle.write(
            " & Prefill & Generation & Prefill & Generation & "
            "Prefill & Generation \\\\\n"
        )
        handle.write("\\hline\n")
        for model in models:
            latex_model = model.replace("_", "\\_")
            cells = []
            for metric in PEAK_METRICS:
                for phase in ("input", "generation"):
                    row = peak_lookup[(model, metric, phase)]
                    cells.append(
                        f"{row['peak_transition']} "
                        f"({row['normalized_peak_depth']:.2f})"
                    )
            handle.write(f"{latex_model} & " + " & ".join(cells) + " \\\\\n")
        handle.write("\\end{tabular}\n")

    slowdown = validation["middle_slowdown"]
    slowdown_fields = [
        "model", "task", "phase", "effect", "ci_low", "ci_high",
        "null_median", "p_holm", "passes", "n_samples", "n_conditions",
        "n_layers",
    ]
    with open(
        os.path.join(STATS_DIR, "middle_slowdown_table.csv"), "w", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=slowdown_fields)
        writer.writeheader()
        for row in slowdown["results"]:
            writer.writerow({
                **{key: row.get(key) for key in slowdown_fields},
                "ci_low": row["ci95"][0],
                "ci_high": row["ci95"][1],
            })

    with open(
        os.path.join(STATS_DIR, "middle_slowdown_summary.tex"), "w"
    ) as handle:
        handle.write("\\begin{tabular}{llrrr}\n")
        handle.write(
            "Task & Phase & Median slowdown [model range] & Pass & "
            "$\\max p_{Holm}$ \\\\\n"
        )
        handle.write("\\hline\n")
        for task in sorted(slowdown["summary"]):
            for phase in ("input", "generation"):
                row = slowdown["summary"][task].get(phase)
                if not row:
                    continue
                handle.write(
                    f"{task.title()} & "
                    f"{'Prefill' if phase == 'input' else 'Generation'} & "
                    f"{100 * row['median_effect']:.2f}\\% "
                    f"[{100 * row['model_range'][0]:.2f}, "
                    f"{100 * row['model_range'][1]:.2f}] & "
                    f"{row['passed_models']}/{row['n_models']} & "
                    f"{row['max_p_holm']:.3g} \\\\\n"
                )
        handle.write("\\end{tabular}\n")


def run_validation(*, force: bool = False) -> dict | None:
    if not force and os.path.isfile(VALIDATION_PATH):
        print("  [depth_structure] validation exists, skipping")
        with open(VALIDATION_PATH) as handle:
            return json.load(handle)
    validation = compute_validation()
    if validation is None:
        print("  [depth_structure] displacement/rotation results not found")
        return None
    os.makedirs(STATS_DIR, exist_ok=True)
    with open(VALIDATION_PATH, "w") as handle:
        json.dump(validation, handle, indent=2)
    _write_tables(validation)
    print(f"  -> {VALIDATION_PATH}")
    return validation


def _plot_metric_grid(
    validation: dict, metrics: tuple[str, str], title: str, filename: str
) -> None:
    rows = validation["results"]
    models = sorted({row["model"] for row in rows})
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), squeeze=False)
    for metric_index, metric in enumerate(metrics):
        for phase_index, phase in enumerate(("input", "generation")):
            ax = axes[metric_index, phase_index]
            by_model = {
                row["model"]: row
                for row in rows
                if row["metric"] == metric and row["phase"] == phase
            }
            present = [model for model in models if model in by_model]
            x = np.arange(len(present))
            effects = np.asarray([100 * by_model[model]["effect"] for model in present])
            ci_low = np.asarray([
                100 * by_model[model]["ci95"][0] for model in present
            ])
            ci_high = np.asarray([
                100 * by_model[model]["ci95"][1] for model in present
            ])
            ax.vlines(x, ci_low, ci_high, linewidth=1.5)
            ax.scatter(x, effects, zorder=3, label="Observed")

            if METRICS[metric]["test"] == "layer_modulation":
                nulls = [100 * by_model[model]["null_median"] for model in present]
                ax.scatter(x, nulls, marker="x", label="Random-layer baseline")
                ax.set_ylabel("Depth variation, SD / mean (%)")
                ax.legend(fontsize=8)
            else:
                ax.axhline(
                    100 * validation["rotation_equivalence_bound"],
                    linestyle="--",
                    color="black",
                    linewidth=1,
                    label="3% equivalence bound",
                )
                ax.set_ylabel("Peak-to-trough / mean (%)")
                ax.legend(fontsize=8)

            ax.set_xticks(x)
            ax.set_xticklabels(present, rotation=35, ha="right", fontsize=8)
            ax.grid(axis="y", alpha=0.2)
            ax.set_title(
                f"{METRICS[metric]['label']} — "
                f"{'Prefill' if phase == 'input' else 'Generation'}"
            )

    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    os.makedirs(PLOTS_DIR, exist_ok=True)
    path = os.path.join(PLOTS_DIR, filename)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {path}")


def _plot_dominant_peaks(validation: dict) -> None:
    rows = validation["dominant_peaks"]
    models = sorted({row["model"] for row in rows})
    fig, axes = plt.subplots(3, 2, figsize=(14, 11), squeeze=False, sharex=True)
    for metric_index, metric in enumerate(PEAK_METRICS):
        for phase_index, phase in enumerate(("input", "generation")):
            ax = axes[metric_index, phase_index]
            by_model = {
                row["model"]: row
                for row in rows
                if row["metric"] == metric and row["phase"] == phase
            }
            present = [model for model in models if model in by_model]
            y = np.arange(len(present))
            depths = [by_model[model]["normalized_peak_depth"] for model in present]
            lows = [by_model[model]["ci95"][0] for model in present]
            highs = [by_model[model]["ci95"][1] for model in present]
            ax.hlines(y, lows, highs, linewidth=1.5)
            ax.scatter(depths, y, zorder=3)
            ax.axvline(1 / 3, linestyle="--", color="black", linewidth=0.8)
            ax.axvline(2 / 3, linestyle="--", color="black", linewidth=0.8)
            ax.set_yticks(y)
            ax.set_yticklabels(present, fontsize=8)
            ax.invert_yaxis()
            ax.grid(axis="x", alpha=0.2)
            ax.set_title(
                f"{METRICS[metric]['label']} — "
                f"{'Prefill' if phase == 'input' else 'Generation'}"
            )
            if metric_index == len(PEAK_METRICS) - 1:
                ax.set_xlabel("Normalized layer-transition depth")
    fig.suptitle("Dominant depth peaks with 95% bootstrap intervals")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    os.makedirs(PLOTS_DIR, exist_ok=True)
    path = os.path.join(PLOTS_DIR, "dominant_peak_layers.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {path}")


def _plot_middle_slowdown(validation: dict) -> None:
    rows = validation["middle_slowdown"]["results"]
    tasks = sorted({row["task"] for row in rows})
    models = sorted({row["model"] for row in rows})
    fig, axes = plt.subplots(
        len(tasks), 2, figsize=(14, 4.5 * len(tasks)), squeeze=False, sharey=True
    )
    for task_index, task in enumerate(tasks):
        for phase_index, phase in enumerate(("input", "generation")):
            ax = axes[task_index, phase_index]
            by_model = {
                row["model"]: row
                for row in rows
                if row["task"] == task and row["phase"] == phase
            }
            present = [model for model in models if model in by_model]
            x = np.arange(len(present))
            effects = np.array([
                100 * by_model[model]["effect"] for model in present
            ])
            lows = np.array([
                100 * by_model[model]["ci95"][0] for model in present
            ])
            highs = np.array([
                100 * by_model[model]["ci95"][1] for model in present
            ])
            colors = [
                "tab:blue" if by_model[model]["passes"] else "tab:orange"
                for model in present
            ]
            ax.vlines(x, lows, highs, color=colors, linewidth=1.5)
            ax.scatter(x, effects, c=colors, zorder=3)
            ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
            ax.set_xticks(x)
            ax.set_xticklabels(present, rotation=30, ha="right", fontsize=8)
            ax.set_title(
                f"{task.title()} — "
                f"{'Prefill' if phase == 'input' else 'Generation'}"
            )
            ax.set_ylabel("Middle slowdown (% of profile mean)")
            ax.grid(axis="y", alpha=0.2)
    fig.suptitle(
        "Relative displacement is lower in the middle third\n"
        "95% hierarchical-bootstrap intervals; orange = does not pass "
        "Holm-corrected test"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    os.makedirs(PLOTS_DIR, exist_ok=True)
    path = os.path.join(PLOTS_DIR, "middle_layer_slowdown.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {path}")


def plot_validation(validation: dict | None = None) -> None:
    if validation is None:
        validation = run_validation()
    if validation is None:
        return
    _plot_metric_grid(
        validation,
        ("relative_displacement", "rotation_magnitude"),
        "Depth structure of residual-stream geometry",
        "depth_structure_validation.png",
    )
    _plot_metric_grid(
        validation,
        ("procrustes_residual", "angle_concentration"),
        "Depth structure beyond rotation magnitude",
        "rotation_structure_validation.png",
    )
    _plot_dominant_peaks(validation)
    _plot_middle_slowdown(validation)


def run_group(group: str, *, force: bool = False) -> None:
    if group != "rotation":
        return
    print("\n=== Statistical Validation ===")
    run_validation(force=force)


def plot_group(group: str) -> None:
    if group != "rotation":
        return
    plot_validation()

