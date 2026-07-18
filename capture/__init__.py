"""Capture package — activation hooking, inference helpers, and model loading."""

from capture.hooks import (
    ActivationCapture,
    AsyncWriter,
    save_input_activations,
    save_generation_activations,
    load_activations,
)
from capture.inference import tokenize_prompt
from capture.model import load_model, get_device, empty_device_cache
