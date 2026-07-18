"""Displacement-specific plot wrappers (thin wrappers around plotting.core)."""

from __future__ import annotations

from plotting.core import plot_metric_multi_model, plot_input_generation_grid


def plot_displacement_multi_model(
    all_models_data,
    title="Inter-layer Displacement — All Models (Input)",
    save_path=None,
    ylabel="Displacement magnitude",
):
    plot_metric_multi_model(all_models_data, title=title, ylabel=ylabel, save_path=save_path)


def plot_displacement_input_generation(
    input_data,
    generation_data,
    title="Inter-layer Activation Displacement",
    left_col_title="Input Prompt",
    right_col_title="Generated Tokens",
    save_path=None,
):
    plot_input_generation_grid(
        input_data, generation_data,
        title=title,
        ylabel="Displacement magnitude",
        left_col_title=left_col_title,
        right_col_title=right_col_title,
        save_path=save_path,
    )
