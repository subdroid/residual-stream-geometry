"""Analysis package — shared helpers and public API re-exports."""

import numpy as np
import torch

_DEVICE_CACHE = None


def get_device():
    global _DEVICE_CACHE
    if _DEVICE_CACHE is None:
        if torch.cuda.is_available():
            _DEVICE_CACHE = torch.device("cuda")
        elif torch.backends.mps.is_available():
            _DEVICE_CACHE = torch.device("mps")
        else:
            _DEVICE_CACHE = torch.device("cpu")
    return _DEVICE_CACHE


def as_float_tensor(x, device) -> torch.Tensor:
    """Ensure (N, hidden_dim) float32 tensor on *device*; no-op if already there."""
    if not isinstance(x, torch.Tensor):
        x = torch.from_numpy(np.asarray(x))
    if x.device != device or x.dtype != torch.float32:
        x = x.to(device=device, dtype=torch.float32)
    return x.reshape(-1, x.shape[-1])


def center_activations(activation_data, device=None):
    """Mean-center activations across the token dimension at each layer."""
    if device is None:
        device = get_device()
    points = torch.from_numpy(np.asarray(activation_data)).float().to(device)
    if points.ndim == 1:
        points = points.unsqueeze(0).unsqueeze(0)
    elif points.ndim == 2:
        points = points.unsqueeze(1)
    centroids = points.mean(dim=1, keepdim=True)
    return points - centroids


def to_serializable(d):
    """Convert numpy/torch values in a dict to plain lists for JSON."""
    return {
        k: v.tolist() if isinstance(v, (np.ndarray, torch.Tensor)) else v
        for k, v in d.items()
    }
