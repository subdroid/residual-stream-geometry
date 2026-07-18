from __future__ import annotations

import os
import sys
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def empty_device_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


def load_model(
    model_id: str = None,
    *,
    cache_dir: str | None = None,
    device_map: str | dict[str, Any] | None = None,
    torch_dtype: torch.dtype | str | None = None,
    trust_remote_code: bool = True,
    **from_pretrained_kwargs: Any
):
    if model_id is None:
        print("Model name is not provided. Exiting...")
        sys.exit()

    if cache_dir is None:
        cache_dir = os.path.join(os.getcwd(), "hf_cache")

    device = get_device()

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        cache_dir=cache_dir,
        trust_remote_code=trust_remote_code,
    )

    if torch_dtype is None:
        if device.type == "mps":
            torch_dtype = torch.float16
        else:
            torch_dtype = getattr(torch, "bfloat16", torch.float16)

    # device_map="auto" only applies to CUDA; MPS/CPU need explicit .to(device)
    if device_map is None:
        device_map = "auto" if device.type == "cuda" else None

    load_kwargs: dict[str, Any] = {
        "cache_dir": cache_dir,
        "dtype": torch_dtype,
        "trust_remote_code": trust_remote_code,
        **from_pretrained_kwargs,
    }
    if device_map is not None:
        load_kwargs["device_map"] = device_map

    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)

    if device_map is None:
        model = model.to(device)

    print(f"Model loaded on {next(model.parameters()).device} ({torch_dtype})")
    model.eval()

    return model, tokenizer
