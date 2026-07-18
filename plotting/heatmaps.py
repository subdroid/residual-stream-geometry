"""All heatmap variants (context-shift, Procrustes-bucket, axis-rotation)."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


def _heatmap_grid(
    all_models_data: dict[str, dict],
    title: str,
    colorbar_label: str,
    cmap_name: str = "inferno",
    bucket_labels: list[str] | None = None,
    normalize_per_model: bool = True,
    save_path: str | None = None,
    xlabel: str = "Token position bucket",
):
    """Internal: render a grid of layer x bucket heatmaps, one per model."""
    sorted_models = sorted(all_models_data.keys())
    n_models = len(sorted_models)
    ncols = min(n_models, 3)
    nrows = (n_models + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(7 * ncols, 5 * nrows), squeeze=False)

    for idx, model_label in enumerate(sorted_models):
        ax = axes[idx // ncols, idx % ncols]
        per_layer_data = all_models_data[model_label]
        sorted_keys = sorted(per_layer_data.keys(), key=lambda k: int(k))
        n_layers = len(sorted_keys)
        if n_layers == 0:
            continue

        n_buckets = len(per_layer_data[sorted_keys[0]])
        heatmap = np.zeros((n_layers, n_buckets))
        for li, k in enumerate(sorted_keys):
            for bi in range(n_buckets):
                heatmap[li, bi] = np.mean(per_layer_data[k][bi])

        if normalize_per_model:
            h_min, h_max = heatmap.min(), heatmap.max()
            if h_max > h_min:
                heatmap = (heatmap - h_min) / (h_max - h_min)

        if bucket_labels is None:
            bl = [f"{i / n_buckets:.0%}-{(i + 1) / n_buckets:.0%}" for i in range(n_buckets)]
        else:
            bl = bucket_labels

        im = ax.imshow(heatmap, aspect="auto", origin="lower", cmap=cmap_name)
        ax.set_xticks(range(n_buckets))
        ax.set_xticklabels(bl, fontsize=8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Layer")
        ax.set_title(model_label, fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=colorbar_label)

    for idx in range(n_models, nrows * ncols):
        axes[idx // ncols, idx % ncols].set_visible(False)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved -> {save_path}")
    plt.close(fig)


# ---- Public API ----

def plot_context_shift_heatmaps(
    all_models_data,
    title="Displacement by Token Position Bucket",
    bucket_labels=None,
    normalize_per_model=True,
    save_path=None,
):
    cb = "Normalized displacement" if normalize_per_model else "Displacement"
    _heatmap_grid(
        all_models_data, title=title, colorbar_label=cb,
        cmap_name="inferno", bucket_labels=bucket_labels,
        normalize_per_model=normalize_per_model, save_path=save_path,
    )


def plot_procrustes_heatmaps(
    all_models_data,
    metric="procrustes_distance",
    title="Procrustes Distance by Token Position Bucket",
    bucket_labels=None,
    normalize_per_model=True,
    save_path=None,
):
    cb_map = {
        "procrustes_distance": ("Normalized Procrustes dist." if normalize_per_model
                                else "Procrustes distance"),
        "rotation_magnitude": ("Normalized rotation mag." if normalize_per_model
                               else "Rotation magnitude ||R - I||_F"),
        "residual_angle": ("Normalized residual angle" if normalize_per_model
                           else "Mean residual angle (rad)"),
    }
    cmap_map = {
        "procrustes_distance": "inferno",
        "rotation_magnitude": "viridis",
        "residual_angle": "magma",
    }
    _heatmap_grid(
        all_models_data, title=title,
        colorbar_label=cb_map.get(metric, metric),
        cmap_name=cmap_map.get(metric, "viridis"),
        bucket_labels=bucket_labels,
        normalize_per_model=normalize_per_model, save_path=save_path,
    )


def plot_axis_rotation_heatmaps(
    all_models_data,
    title="Per-Axis Rotation Angles by Layer",
    axis_stride=1,
    normalize_per_model=True,
    save_path=None,
):
    """Heatmap of mean axis rotation angles across hidden dimensions."""
    sorted_models = sorted(all_models_data.keys())
    n_models = len(sorted_models)
    ncols = min(n_models, 3)
    nrows = (n_models + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(8 * ncols, 5 * nrows), squeeze=False)

    for idx, model_label in enumerate(sorted_models):
        ax = axes[idx // ncols, idx % ncols]
        per_layer_data = all_models_data[model_label]
        sorted_keys = sorted(per_layer_data.keys(), key=lambda k: int(k))
        n_layers = len(sorted_keys)
        if n_layers == 0:
            continue

        n_axes = len(per_layer_data[sorted_keys[0]])
        axis_indices = np.arange(0, n_axes, axis_stride)
        heatmap = np.zeros((n_layers, len(axis_indices)))
        for li, k in enumerate(sorted_keys):
            angles = np.asarray(per_layer_data[k], dtype=np.float64)
            heatmap[li, :] = angles[axis_indices]

        if normalize_per_model:
            h_min, h_max = heatmap.min(), heatmap.max()
            if h_max > h_min:
                heatmap = (heatmap - h_min) / (h_max - h_min)

        im = ax.imshow(heatmap, aspect="auto", origin="lower", cmap="cividis")
        xlabel = "Hidden axis index" if axis_stride == 1 else f"Hidden axis index (stride={axis_stride})"
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Layer")
        ax.set_title(model_label, fontsize=10)
        cb_label = "Normalized angle (rad)" if normalize_per_model else "Angle (rad)"
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=cb_label)

    for idx in range(n_models, nrows * ncols):
        axes[idx // ncols, idx % ncols].set_visible(False)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved -> {save_path}")
    plt.close(fig)
