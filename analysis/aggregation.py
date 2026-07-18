"""Shared aggregation helpers for collecting per-layer statistics across prompts."""

import numpy as np
import torch
from tqdm import tqdm


def per_layer_distribution_summary(entries, key="translation_change"):
    """Concatenate per-token magnitude tensors into {layer: flat_numpy_array}."""
    per_layer_data = {}
    for data_dict in tqdm(entries.values(), desc="Aggregating per-layer distributions"):
        magnitudes = data_dict[key]
        for layer_index, layer_vals in enumerate(magnitudes):
            per_layer_data.setdefault(layer_index, []).append(layer_vals)

    for layer_index in per_layer_data:
        per_layer_data[layer_index] = torch.cat(per_layer_data[layer_index]).cpu().numpy()
    return per_layer_data


def per_layer_scalar_summary(entries, key):
    """Aggregate per-token scalars into {layer_index: flat_numpy_array}."""
    per_layer = {}
    for data_dict in entries.values():
        vals = data_dict[key]
        for layer_idx, layer_vals in enumerate(vals):
            per_layer.setdefault(layer_idx, []).append(layer_vals)
    for layer_idx in per_layer:
        per_layer[layer_idx] = torch.cat(per_layer[layer_idx]).cpu().numpy()
    return per_layer


def create_context_shift_plot_data(entries, num_buckets=5, key="translation_change"):
    """Bucket displacement by token position within the sequence."""
    per_layer_data = {}
    for data_dict in tqdm(entries.values(), desc="Computing context-shift buckets"):
        magnitudes = data_dict[key]
        for layer_index, layer_magnitudes in enumerate(magnitudes):
            if layer_index not in per_layer_data:
                per_layer_data[layer_index] = [[] for _ in range(num_buckets)]
            n_tokens = layer_magnitudes.shape[0]
            bucket_edges = torch.linspace(0, n_tokens, num_buckets + 1).long()
            for b in range(num_buckets):
                bucket_mean = layer_magnitudes[bucket_edges[b]:bucket_edges[b + 1]].mean()
                per_layer_data[layer_index][b].append(bucket_mean.item())

    for layer_index in per_layer_data:
        per_layer_data[layer_index] = np.array(per_layer_data[layer_index])
    return per_layer_data


def aggregate_scalar_per_layer(entries, key):
    """Collect per-prompt scalars into {layer_index: [values]}."""
    per_layer_data = {}
    for data_dict in entries.values():
        for layer_index, val in enumerate(data_dict[key]):
            per_layer_data.setdefault(layer_index, []).append(val)
    return per_layer_data


def aggregate_list_per_layer(entries, key):
    """Flatten variable-length per-prompt lists into {layer_index: [all values]}.

    Each entry[key] is a list-of-lists: one inner list per layer transition,
    where each inner list has zero or more values (e.g. principal rotation
    angles).  All values for a given layer are concatenated across prompts.
    """
    per_layer_data: dict[int, list[float]] = {}
    for data_dict in entries.values():
        for layer_index, vals in enumerate(data_dict[key]):
            per_layer_data.setdefault(layer_index, []).extend(vals)
    return per_layer_data


def aggregate_bucket_per_layer(entries, key, num_buckets):
    """Collect per-prompt bucket arrays into {layer_index: np.array}."""
    context_shift_plot_data = {}
    for data_dict in entries.values():
        for layer_index, bucket_vals in enumerate(data_dict[key]):
            if layer_index not in context_shift_plot_data:
                context_shift_plot_data[layer_index] = [[] for _ in range(num_buckets)]
            for b, val in enumerate(bucket_vals):
                context_shift_plot_data[layer_index][b].append(val)

    for layer_index in context_shift_plot_data:
        context_shift_plot_data[layer_index] = np.array(context_shift_plot_data[layer_index])
    return context_shift_plot_data


def aggregate_axis_rotation_per_layer(entries, key):
    """Mean axis rotation angles across prompts: {layer: [d angles]}."""
    per_layer_sums = {}
    per_layer_counts = {}
    for data_dict in entries.values():
        for layer_index, angles in enumerate(data_dict[key]):
            angles = np.asarray(angles, dtype=np.float64)
            if layer_index not in per_layer_sums:
                per_layer_sums[layer_index] = np.zeros_like(angles)
                per_layer_counts[layer_index] = 0
            per_layer_sums[layer_index] += angles
            per_layer_counts[layer_index] += 1

    return {
        layer_index: (per_layer_sums[layer_index] / per_layer_counts[layer_index]).tolist()
        for layer_index in per_layer_sums
    }
