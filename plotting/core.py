"""Shared plotting primitives used by displacement and rotation plots."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors


def model_colors(n_models: int) -> list[str]:
    """Return a list of hex colour strings for *n_models* distinct models."""
    cmap = cm.get_cmap("tab10") if n_models <= 10 else cm.get_cmap("tab20")
    return [mcolors.to_hex(cmap(i / max(n_models - 1, 1))) for i in range(n_models)]


def plot_metric_multi_model(
    all_models_data: dict[str, dict[str | int, list[float]]],
    title: str,
    ylabel: str,
    save_path: str | None = None,
    poly_deg: int = 4,
):
    """Unified mean + IQR + polynomial-fit plot for any per-layer scalar metric.

    Replaces the old `plot_displacement_multi_model` and
    `plot_procrustes_multi_model` which were nearly identical.
    """
    n_models = len(all_models_data)
    colors = model_colors(n_models)

    fig, (ax_raw, ax_fit) = plt.subplots(
        2, 1, figsize=(14, 12), sharex=True, height_ratios=[1, 1],
    )

    x_smooth = np.linspace(0, 1, 200)

    for idx, (model_label, per_layer_data) in enumerate(sorted(all_models_data.items())):
        sorted_keys = sorted(per_layer_data.keys(), key=lambda k: int(k))
        n_layers = len(sorted_keys)
        if n_layers == 0:
            continue

        depth = np.linspace(0, 1, n_layers)
        means = np.array([np.mean(per_layer_data[k]) for k in sorted_keys])
        q25 = np.array([np.percentile(per_layer_data[k], 25) for k in sorted_keys])
        q75 = np.array([np.percentile(per_layer_data[k], 75) for k in sorted_keys])

        color = colors[idx]

        ax_raw.plot(depth, means, "-o", color=color, markersize=3,
                    linewidth=1.5, label=model_label, zorder=5)
        ax_raw.fill_between(depth, q25, q75, color=color, alpha=0.15)

        coeffs = np.polyfit(depth, means, poly_deg)
        y_fit = np.polyval(coeffs, x_smooth)
        y_min, y_max = y_fit.min(), y_fit.max()
        y_norm = (y_fit - y_min) / (y_max - y_min) if y_max > y_min else y_fit * 0
        means_norm = (means - y_min) / (y_max - y_min) if y_max > y_min else means * 0

        offset = idx * 1.5
        ax_fit.plot(x_smooth, y_norm + offset, color=color, linewidth=2, label=model_label)
        ax_fit.scatter(depth, means_norm + offset, color=color, s=10, alpha=0.3, zorder=4)
        ax_fit.axhline(offset, color=color, linewidth=0.5, alpha=0.3, linestyle="--")

    ax_raw.set_ylabel(ylabel)
    ax_raw.legend(loc="upper right", fontsize=8, ncol=max(1, n_models // 6))
    ax_raw.grid(axis="y", alpha=0.3)
    ax_raw.set_title("Raw data (mean + IQR)", fontsize=11)

    ax_fit.set_xlabel("Normalized depth (layer / total layers)")
    ax_fit.set_ylabel("")
    ax_fit.set_yticks([i * 1.5 for i in range(n_models)])
    ax_fit.set_yticklabels([label for label, _ in sorted(all_models_data.items())], fontsize=8)
    ax_fit.grid(axis="y", alpha=0)
    ax_fit.set_title(f"Polynomial fit (degree {poly_deg}) — normalized & offset per model", fontsize=11)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved -> {save_path}")
    plt.close(fig)


def plot_column(
    ax_raw,
    ax_fit,
    all_models_data: dict[str, dict],
    colors: list[str],
    col_title: str,
    ylabel: str = "Displacement magnitude",
    poly_deg: int = 4,
):
    """Populate a raw+fit column pair for a single activation phase.

    Unifies the old `_plot_column` and `_plot_procrustes_column`.
    """
    n_models = len(all_models_data)
    x_smooth = np.linspace(0, 1, 200)
    sorted_labels = sorted(all_models_data.keys())

    for idx, model_label in enumerate(sorted_labels):
        per_layer_data = all_models_data[model_label]
        sorted_keys = sorted(per_layer_data.keys(), key=lambda k: int(k))
        n_layers = len(sorted_keys)
        if n_layers == 0:
            continue

        depth = np.linspace(0, 1, n_layers)
        means = np.array([np.mean(per_layer_data[k]) for k in sorted_keys])
        q25 = np.array([np.percentile(per_layer_data[k], 25) for k in sorted_keys])
        q75 = np.array([np.percentile(per_layer_data[k], 75) for k in sorted_keys])

        color = colors[idx]

        ax_raw.plot(depth, means, "-o", color=color, markersize=3,
                    linewidth=1.5, label=model_label, zorder=5)
        ax_raw.fill_between(depth, q25, q75, color=color, alpha=0.15)

        coeffs = np.polyfit(depth, means, poly_deg)
        y_fit = np.polyval(coeffs, x_smooth)
        y_min, y_max = y_fit.min(), y_fit.max()
        y_norm = (y_fit - y_min) / (y_max - y_min) if y_max > y_min else y_fit * 0
        means_norm = (means - y_min) / (y_max - y_min) if y_max > y_min else means * 0

        offset = idx * 1.5
        ax_fit.plot(x_smooth, y_norm + offset, color=color, linewidth=2, label=model_label)
        ax_fit.scatter(depth, means_norm + offset, color=color, s=10, alpha=0.3, zorder=4)
        ax_fit.axhline(offset, color=color, linewidth=0.5, alpha=0.3, linestyle="--")

    ax_raw.set_title(f"{col_title} — Raw (mean + IQR)", fontsize=11)
    ax_raw.set_ylabel(ylabel)
    ax_raw.grid(axis="y", alpha=0.3)

    ax_fit.set_title(f"{col_title} — Poly fit (normalized & offset)", fontsize=11)
    ax_fit.set_xlabel("Normalized depth (layer / total layers)")
    ax_fit.set_ylabel("")
    ax_fit.set_yticks([i * 1.5 for i in range(n_models)])
    ax_fit.set_yticklabels(sorted_labels, fontsize=8)
    ax_fit.grid(axis="y", alpha=0)


def plot_input_generation_grid(
    input_data: dict[str, dict],
    generation_data: dict[str, dict],
    title: str,
    ylabel: str,
    left_col_title: str = "Input Prompt",
    right_col_title: str = "Generated Tokens",
    save_path: str | None = None,
):
    """2x2 grid: columns = Input/Generation, rows = Raw / Poly fit.

    Unifies the old `plot_displacement_input_generation` and
    `plot_procrustes_input_generation`.
    """
    all_labels = sorted(set(list(input_data.keys()) + list(generation_data.keys())))
    n_models = len(all_labels)
    colors = model_colors(n_models)

    fig, axes = plt.subplots(2, 2, figsize=(20, 12), sharex=True)
    ax_raw_in, ax_raw_gen = axes[0, 0], axes[0, 1]
    ax_fit_in, ax_fit_gen = axes[1, 0], axes[1, 1]

    plot_column(ax_raw_in, ax_fit_in, input_data, colors, left_col_title, ylabel=ylabel)
    plot_column(ax_raw_gen, ax_fit_gen, generation_data, colors, right_col_title, ylabel=ylabel)

    ax_raw_in.legend(loc="upper right", fontsize=7, ncol=max(1, n_models // 6))

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved -> {save_path}")
    plt.close(fig)
