"""Displacement-based analysis: velocity, relative displacement, curvature."""

import os

import numpy as np
import torch
from tqdm import tqdm

from analysis import get_device, center_activations, to_serializable
from analysis.aggregation import (
    per_layer_distribution_summary,
    per_layer_scalar_summary,
    create_context_shift_plot_data,
)


def get_translation_change(centered_activation_data):
    """Absolute displacement magnitude ||h(l+1) - h(l)|| per token (centered)."""
    layer_base = centered_activation_data[:-1]
    layer_next = centered_activation_data[1:]
    return torch.norm(layer_next - layer_base, dim=-1)


def get_relative_displacement(activation_data, device=None):
    """Relative displacement ||v(l)|| / ||h(l)|| per token per layer transition.

    Normalizes absolute displacement by the stream norm at the source layer,
    controlling for norm growth in Pre-LN architectures.
    """
    if device is None:
        device = get_device()
    points = torch.from_numpy(np.asarray(activation_data)).float().to(device)
    if points.ndim == 2:
        points = points.unsqueeze(1)
    velocity = points[1:] - points[:-1]
    velocity_norm = torch.norm(velocity, dim=-1)
    source_norm = torch.norm(points[:-1], dim=-1).clamp(min=1e-8)
    return velocity_norm / source_norm


def get_curvature(activation_data, device=None):
    """Discrete curvature κ(l) = ||a(l)|| / ||v(l)||^2.

    Defined for layers 1..L-2 (second-order quantity).
    """
    if device is None:
        device = get_device()
    points = torch.from_numpy(np.asarray(activation_data)).float().to(device)
    if points.ndim == 2:
        points = points.unsqueeze(1)
    velocity = points[1:] - points[:-1]
    acceleration = velocity[1:] - velocity[:-1]
    accel_norm = torch.norm(acceleration, dim=-1)
    vel_norm_sq = torch.norm(velocity[:-1], dim=-1).square().clamp(min=1e-16)
    return accel_norm / vel_norm_sq


def get_velocity_direction_consistency(activation_data, device=None):
    """Cosine similarity between consecutive velocity vectors: cos(v(l), v(l+1)).

    High values = smooth, consistent flow.  Low/negative = sharp turns.
    Defined for layers 1..L-2 (same indexing as curvature).
    """
    if device is None:
        device = get_device()
    points = torch.from_numpy(np.asarray(activation_data)).float().to(device)
    if points.ndim == 2:
        points = points.unsqueeze(1)
    velocity = points[1:] - points[:-1]
    v_curr = velocity[:-1]
    v_next = velocity[1:]
    dot = (v_curr * v_next).sum(dim=-1)
    norms = (
        torch.norm(v_curr, dim=-1).clamp(min=1e-8)
        * torch.norm(v_next, dim=-1).clamp(min=1e-8)
    )
    return dot / norms


def analyze_interlayer_displacement(activation_data, path_prefix,
                                    primary_metric="translation_change"):
    """Run the full displacement analysis pipeline on a set of activation files.

    Parameters
    ----------
    primary_metric : str
        Which per-token metric drives the main violin and context-shift plots.
        ``"translation_change"`` (centered absolute displacement) is appropriate
        for input/prefill where all tokens share one forward pass.
        ``"relative_displacement"`` (raw, norm-normalised) is appropriate for
        generation where each token comes from a separate forward pass and
        centering across tokens is not meaningful.

    Returns a dict containing per-prompt raw data and aggregated plot data.
    """
    print(len(activation_data))
    dict_activations = {}
    for file_hash, activation in tqdm(
        activation_data.items(), desc="Displacement analysis"
    ):
        path = os.path.join(path_prefix, activation)
        try:
            np_data = np.load(path)
        except Exception as e:
            print(f"\nSkipping {path}: {e}")
            continue
        data_ = np_data["data"]
        centered_data = center_activations(data_)
        dict_activations[file_hash] = {
            "translation_change": get_translation_change(centered_data),
            "relative_displacement": get_relative_displacement(data_),
            "curvature": get_curvature(data_),
            "velocity_direction_consistency": get_velocity_direction_consistency(data_),
        }

    entries = {
        fh: dd for fh, dd in dict_activations.items()
        if isinstance(dd, dict) and "translation_change" in dd
    }

    per_layer_data = per_layer_distribution_summary(entries, key=primary_metric)
    context_shift = create_context_shift_plot_data(entries, key=primary_metric)
    rel_disp = per_layer_scalar_summary(entries, "relative_displacement")
    curv = per_layer_scalar_summary(entries, "curvature")
    vel_dir = per_layer_scalar_summary(entries, "velocity_direction_consistency")

    for file_hash in list(entries.keys()):
        for key in ("translation_change", "relative_displacement", "curvature",
                     "velocity_direction_consistency"):
            val = dict_activations[file_hash].get(key)
            if isinstance(val, torch.Tensor):
                dict_activations[file_hash][key] = val.cpu().tolist()
            elif isinstance(val, np.ndarray):
                dict_activations[file_hash][key] = val.tolist()

    dict_activations["per_layer_data_violin_plot"] = to_serializable(per_layer_data)
    dict_activations["context_shift_plot_data"] = to_serializable(context_shift)
    dict_activations["primary_metric"] = primary_metric
    dict_activations["relative_displacement_violin"] = to_serializable(rel_disp)
    dict_activations["curvature_violin"] = to_serializable(curv)
    dict_activations["velocity_direction_violin"] = to_serializable(vel_dir)
    return dict_activations
