"""Procrustes / rotation-specific plot wrappers (thin wrappers around plotting.core)."""

from __future__ import annotations

from plotting.core import plot_metric_multi_model, plot_input_generation_grid

_YLABEL_MAP = {
    "procrustes_distance": "Procrustes distance (normalized residual)",
    "rotation_magnitude": "Rotation magnitude ||R - I||_F",
    "principal_angles": "Principal rotation angle (rad)",
    "sv_top5_ratio": "Top-5 SV fraction of total",
    "effective_rank": "Effective rank (exp entropy of SV distribution)",
}


def plot_procrustes_multi_model(
    all_models_data,
    metric="procrustes_distance",
    title="Inter-layer Procrustes Distance — All Models",
    save_path=None,
):
    ylabel = _YLABEL_MAP.get(metric, metric)
    plot_metric_multi_model(all_models_data, title=title, ylabel=ylabel, save_path=save_path)


def plot_procrustes_input_generation(
    input_data,
    generation_data,
    metric="procrustes_distance",
    title="Inter-layer Procrustes Distance",
    left_col_title="Input Prompt",
    right_col_title="Generated Tokens",
    save_path=None,
):
    ylabel = _YLABEL_MAP.get(metric, metric)
    plot_input_generation_grid(
        input_data, generation_data,
        title=title,
        ylabel=ylabel,
        left_col_title=left_col_title,
        right_col_title=right_col_title,
        save_path=save_path,
    )
