"""Shared helpers for metric modules.

Each metric file should only define *what* to compute and plot labels.
This module handles the repetitive parts:

  1. COMPUTE  — walk .npz activation files in an output folder
  2. AGGREGATE — collapse per-token / per-file JSON into per-layer stats
  3. PLOT     — draw mean-vs-layer grid figures

Typical usage in a metric module::

    from metrics.common import process_activation_dir, plot_task_phases

    def process(act_dir):
        return process_activation_dir(act_dir, my_compute_fn)

    def plot():
        plot_task_phases(RESULTS_DIR, PLOTS_DIR, "my_metric.json",
                         title="...", ylabel="...", tag="my_metric")
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

# One phase (input or generation): {filename: values_from_that_file}
PhaseData = dict[str, Any]

# Loaded and aggregated: {task: {label: {input, generation, input_std, generation_std}}}
TaskResults = dict[str, dict[str, dict[str, list[float]]]]

# How to collapse raw per-file values into one mean ± std curve per layer.
AggregateMode = Literal[
    "per_file",  # mean tokens within each file, then stats across files
    "pooled",    # pool all tokens from all files, then stats per layer
    "scalar",    # one scalar per layer per file (e.g. rotation magnitude)
    "nested",    # file values are dicts; read nested_key first (angle/sv stats)
]


# ---------------------------------------------------------------------------
# 1. Compute — process activation .npz files
# ---------------------------------------------------------------------------

# Filename markers that distinguish prefill vs generation captures.
PHASES = (("input", "_input_"), ("generation", "_step_"))


def process_activation_dir(act_dir: str, compute: Callable[[Any], Any]) -> dict:
    """Apply *compute* to every input/generation .npz file in *act_dir*.

    Returns ``{"input": {filename: result, ...}, "generation": {...}}``.
    """
    results: dict[str, dict[str, Any]] = {"input": {}, "generation": {}}

    for phase, marker in PHASES:
        files = [f for f in os.listdir(act_dir) if f.endswith(".npz") and marker in f]
        desc = f"  {os.path.basename(act_dir)} [{phase}]"

        for fname in tqdm(files, desc=desc):
            path = os.path.join(act_dir, fname)
            try:
                activations = np.load(path)["data"]
            except Exception as exc:
                print(f"  Skipping {path}: {exc}")
                continue
            results[phase][fname] = compute(activations)

    return results


# ---------------------------------------------------------------------------
# 2. Aggregate — per-layer mean ± std from saved JSON
# ---------------------------------------------------------------------------


def _mean_and_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    return float(np.mean(values)), float(np.std(values))


def _stats_by_layer(values_by_layer: dict[int, list[float]]) -> tuple[list[float], list[float]]:
    """Turn {layer_index: [values...]} into parallel mean and std lists."""
    if not values_by_layer:
        return [], []

    means, stds = [], []
    for layer in range(max(values_by_layer) + 1):
        mean, std = _mean_and_std(values_by_layer.get(layer, []))
        means.append(mean)
        stds.append(std)
    return means, stds


def _collect_per_file_means(phase_data: PhaseData) -> dict[int, list[float]]:
    """Each file contributes one mean per layer; collect those file-level means."""
    by_layer: dict[int, list[float]] = {}

    for file_values in phase_data.values():
        if not file_values:
            continue
        for layer_idx, token_values in enumerate(file_values):
            layer_mean = float(np.mean(token_values)) if token_values else 0.0
            by_layer.setdefault(layer_idx, []).append(layer_mean)

    return by_layer


def _collect_pooled(phase_data: PhaseData) -> dict[int, list[float]]:
    """Pool every token value from every file, grouped by layer."""
    by_layer: dict[int, list[float]] = {}

    for file_values in phase_data.values():
        for layer_idx, token_values in enumerate(file_values):
            by_layer.setdefault(layer_idx, []).extend(token_values)

    return by_layer


def _collect_scalars(phase_data: PhaseData, nested_key: str | None = None) -> dict[int, list[float]]:
    """One scalar per layer per file. With *nested_key*, read that field from a dict."""
    by_layer: dict[int, list[float]] = {}

    for file_values in phase_data.values():
        series = file_values.get(nested_key, []) if nested_key else file_values
        for layer_idx, value in enumerate(series):
            by_layer.setdefault(layer_idx, []).append(float(value))

    return by_layer


def aggregate_phase(
    phase_data: PhaseData,
    mode: AggregateMode,
    nested_key: str | None = None,
) -> tuple[list[float], list[float]]:
    """Collapse one phase's raw file data into per-layer mean ± std."""
    if not phase_data:
        return [], []

    if mode == "per_file":
        by_layer = _collect_per_file_means(phase_data)
    elif mode == "pooled":
        by_layer = _collect_pooled(phase_data)
    elif mode == "nested":
        by_layer = _collect_scalars(phase_data, nested_key)
    else:  # scalar
        by_layer = _collect_scalars(phase_data)

    return _stats_by_layer(by_layer)


# ---------------------------------------------------------------------------
# 2b. Load — walk the results/ tree and aggregate JSON files
# ---------------------------------------------------------------------------


def _iter_conditions(task: str, model_path: str) -> Iterator[tuple[str, str]]:
    """Yield (condition_label, directory) pairs under one model folder."""
    if task == "coding":
        for difficulty in sorted(os.listdir(model_path)):
            path = os.path.join(model_path, difficulty)
            if os.path.isdir(path):
                yield difficulty, path
        return

    if task != "translation":
        return

    for lang_pair in sorted(os.listdir(model_path)):
        pair_path = os.path.join(model_path, lang_pair)
        if not os.path.isdir(pair_path):
            continue
        for lang in sorted(os.listdir(pair_path)):
            path = os.path.join(pair_path, lang)
            if os.path.isdir(path):
                yield f"{lang_pair}/{lang}", path


def _iter_result_jsons(results_dir: str, json_name: str) -> Iterator[tuple[str, str, dict]]:
    """Yield (task, plot_label, raw_json) for each saved result file.

    Plot labels look like ``openai/gpt-4 (en-de/de)`` or ``meta/llama (hard)``.
    """
    if not os.path.isdir(results_dir):
        return

    # results/{metric}/{task}/{vendor}/{model}/...
    for task in sorted(os.listdir(results_dir)):
        task_path = os.path.join(results_dir, task)
        if not os.path.isdir(task_path):
            continue

        for vendor in sorted(os.listdir(task_path)):
            vendor_path = os.path.join(task_path, vendor)
            if not os.path.isdir(vendor_path):
                continue

            for model in sorted(os.listdir(vendor_path)):
                model_path = os.path.join(vendor_path, model)
                if not os.path.isdir(model_path):
                    continue

                for condition, leaf_dir in _iter_conditions(task, model_path):
                    json_path = os.path.join(leaf_dir, json_name)
                    if not os.path.isfile(json_path):
                        continue

                    label = f"{vendor}/{model} ({condition})"
                    with open(json_path) as f:
                        yield task, label, json.load(f)


def load_task_results(
    results_dir: str,
    json_name: str,
    *,
    aggregate: AggregateMode = "per_file",
    nested_key: str | None = None,
) -> TaskResults:
    """Load JSON results and return per-layer mean ± std, grouped by task."""
    task_data: TaskResults = {}

    for task, label, raw in _iter_result_jsons(results_dir, json_name):
        input_mean, input_std = aggregate_phase(raw.get("input", {}), aggregate, nested_key)
        gen_mean, gen_std = aggregate_phase(raw.get("generation", {}), aggregate, nested_key)
        task_data.setdefault(task, {})[label] = {
            "input": input_mean,
            "generation": gen_mean,
            "input_std": input_std,
            "generation_std": gen_std,
        }

    return task_data


# ---------------------------------------------------------------------------
# 3. Plot — grid of model subplots, one line per condition
# ---------------------------------------------------------------------------


def _split_label(label: str, task: str) -> tuple[str, str]:
    """Parse ``vendor/model (condition)`` into subplot title and legend entry."""
    if " (" in label:
        model_name, _, condition = label.partition(" (")
        return model_name, condition.rstrip(")")
    return label, task


def _group_by_model(
    entries: dict[str, dict[str, list[float]]],
    phase: str,
    task: str,
) -> dict[str, dict[str, tuple[list[float], list[float]]]]:
    """Group flat labels by model so each subplot shows one model's conditions."""
    grouped: dict[str, dict[str, tuple[list[float], list[float]]]] = {}

    for label, series in entries.items():
        means = series.get(phase, [])
        if not means:
            continue
        model_name, line_label = _split_label(label, task)
        stds = series.get(f"{phase}_std", [])
        grouped.setdefault(model_name, {})[line_label] = (means, stds)

    return grouped


def _plot_model_grid(
    task: str,
    phase: str,
    models: dict[str, dict[str, tuple[list[float], list[float]]]],
    *,
    title: str,
    ylabel: str,
    subtitle: str,
    plots_dir: str,
    tag: str,
    show_std: bool = True,
    ylim: tuple[float, float] | None = None,
) -> None:
    """One PNG: grid of subplots (one model each), lines = conditions."""
    model_names = sorted(models)
    if not model_names:
        return

    phase_name = "Prefill" if phase == "input" else "Generation"
    cols = min(3, len(model_names))
    rows = (len(model_names) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 5 * rows), squeeze=False)

    for idx, model_name in enumerate(model_names):
        ax = axes[idx // cols, idx % cols]

        for line_label, (means, stds) in sorted(models[model_name].items()):
            layers = range(len(means))
            line, = ax.plot(layers, means, label=line_label, marker="o", markersize=3)
            if show_std and stds:
                ax.fill_between(
                    layers,
                    [m - s for m, s in zip(means, stds)],
                    [m + s for m, s in zip(means, stds)],
                    alpha=0.15,
                    color=line.get_color(),
                )

        ax.set(xlabel="Layer Depth", ylabel=ylabel, title=model_name)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        if ylim is not None:
            ax.set_ylim(*ylim)

    # Hide unused subplot slots in the last row.
    for idx in range(len(model_names), rows * cols):
        axes[idx // cols, idx % cols].set_visible(False)

    fig.suptitle(f"{title} — {task.title()} ({phase_name})  {subtitle}", fontsize=14, y=1.0)
    plt.tight_layout()

    save_path = os.path.join(plots_dir, f"{task}_{phase}.png")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [{tag}] saved: {save_path}")


def plot_task_phases(
    results_dir: str,
    plots_dir: str,
    json_name: str,
    *,
    title: str,
    ylabel: str,
    tag: str,
    subtitle: str = "[mean ± 1σ across sequences]",
    aggregate: AggregateMode = "per_file",
    nested_key: str | None = None,
    show_std: bool = True,
    ylim: tuple[float, float] | None = None,
) -> None:
    """Load results and save one figure per (task, phase) pair."""
    task_data = load_task_results(results_dir, json_name, aggregate=aggregate, nested_key=nested_key)
    if not task_data:
        print(f"  [{tag}] no results found to plot")
        return

    os.makedirs(plots_dir, exist_ok=True)

    for task, entries in sorted(task_data.items()):
        for phase in ("input", "generation"):
            by_model = _group_by_model(entries, phase, task)
            _plot_model_grid(
                task, phase, by_model,
                title=title, ylabel=ylabel, subtitle=subtitle,
                plots_dir=plots_dir, tag=tag,
                show_std=show_std, ylim=ylim,
            )


def plot_submetrics(
    results_dir: str,
    plots_root: str,
    json_name: str,
    submetrics: list[tuple[str, str, str, str]],
    *,
    tag: str,
) -> None:
    """Plot several fields from nested JSON (e.g. angle_stats, sv_stats).

    Each entry is ``(json_field, output_subdir, ylabel, title)``.
    """
    for field, subdir, ylabel, title in submetrics:
        plot_task_phases(
            results_dir,
            os.path.join(plots_root, subdir),
            json_name,
            title=title,
            ylabel=ylabel,
            tag=f"{tag}/{subdir}",
            subtitle="",
            aggregate="nested",
            nested_key=field,
            show_std=False,
        )
