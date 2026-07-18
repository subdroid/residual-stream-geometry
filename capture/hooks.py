import numpy as np
import torch
from torch import nn
from concurrent.futures import ThreadPoolExecutor


def collect_module_names(model: nn.Module):
    return [name for name, _ in model.named_modules() if name]


class AsyncWriter:
    """Offloads compressed .npz writes to a background thread pool."""

    def __init__(self, max_workers=4):
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._futures: list = []

    def submit(self, fn, *args, **kwargs):
        self._futures.append(self._executor.submit(fn, *args, **kwargs))

    def flush(self):
        """Block until all pending writes complete; re-raises the first error."""
        for f in self._futures:
            f.result()
        self._futures.clear()

    def shutdown(self):
        self.flush()
        self._executor.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.shutdown()


def _write_npz(filename, data):
    np.savez_compressed(filename, data=data)


def save_input_activations(
    layer_tensors: list[torch.Tensor], filename: str, writer: AsyncWriter | None = None
):
    """Save prompt-prefill activations (one tensor per layer).

    Stacks into shape [num_layers, prompt_len, hidden_dim] and writes a
    compressed .npz with key ``data``.  When *writer* is provided the
    numpy array is prepared immediately but the disk write is offloaded.
    """
    stacked = torch.stack([t.squeeze(0) for t in layer_tensors])
    data = stacked.float().numpy()
    if writer is not None:
        writer.submit(_write_npz, filename, data)
    else:
        np.savez_compressed(filename, data=data)


def save_generation_activations(
    step_hidden_states: list[list[torch.Tensor]],
    filename: str,
    writer: AsyncWriter | None = None,
):
    """Save per-token generation activations.

    ``step_hidden_states`` is the full list-of-lists produced by
    :class:`ActivationCapture`.  Steps 1..N (the generation steps) are
    concatenated per layer, producing shape [num_layers, num_gen_tokens, hidden_dim].
    When *writer* is provided the disk write is offloaded.
    """
    gen_steps = step_hidden_states[1:]
    if not gen_steps and step_hidden_states:
        # max_new_tokens=1 often completes from prefill logits alone (no decode
        # forward), so use the last prefill position as the generation step.
        gen_steps = [[layer[:, -1:, :] for layer in step_hidden_states[0]]]
    if not gen_steps:
        data = np.array([])
        if writer is not None:
            writer.submit(_write_npz, filename, data)
        else:
            np.savez_compressed(filename, data=data)
        return

    num_layers = len(gen_steps[0])
    per_layer = []
    for layer_idx in range(num_layers):
        cat = torch.cat([step[layer_idx] for step in gen_steps], dim=1).squeeze(0)
        per_layer.append(cat)
    stacked = torch.stack(per_layer)
    data = stacked.float().numpy()
    if writer is not None:
        writer.submit(_write_npz, filename, data)
    else:
        np.savez_compressed(filename, data=data)


def load_activations(filename: str) -> np.ndarray:
    """Load an activation array saved by save_input_activations or
    save_generation_activations.  Returns shape [num_layers, num_tokens, hidden_dim]."""
    return np.load(filename)["data"]


def _get_layers(model: nn.Module):
    """Return the list of transformer layers regardless of architecture."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        # Qwen3, Gemma, LLaMA, Mistral, etc.
        return model.model.layers
    elif hasattr(model, "model") and hasattr(model.model, "decoder") and hasattr(model.model.decoder, "layers"):
        # OPT
        return model.model.decoder.layers
    elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        # Falcon
        return model.transformer.h
    raise ValueError(f"Cannot locate transformer layers for {type(model).__name__}")


def _get_attn_proj(layer: nn.Module):
    """Return the attention output projection module for a given layer."""
    if hasattr(layer, "self_attn"):
        attn = layer.self_attn
    elif hasattr(layer, "self_attention"):
        # Falcon
        attn = layer.self_attention
    else:
        raise ValueError(f"Cannot locate attention module in {type(layer).__name__}")
    if hasattr(attn, "o_proj"):
        return attn.o_proj
    if hasattr(attn, "out_proj"):
        return attn.out_proj
    if hasattr(attn, "dense"):
        return attn.dense
    raise ValueError(f"Cannot locate attn output projection in {type(layer).__name__}")


def _get_ffn_down(layer: nn.Module):
    """Return the FFN down-projection module for a given layer."""
    if hasattr(layer, "mlp") and hasattr(layer.mlp, "down_proj"):
        return layer.mlp.down_proj
    if hasattr(layer, "mlp") and hasattr(layer.mlp, "dense_4h_to_h"):
        # Falcon
        return layer.mlp.dense_4h_to_h
    if hasattr(layer, "mlp") and hasattr(layer.mlp, "fc2"):
        return layer.mlp.fc2
    if hasattr(layer, "fc2"):
        # OPT places fc2 directly on the layer
        return layer.fc2
    raise ValueError(f"Cannot locate FFN down projection in {type(layer).__name__}")


class ActivationCapture:
    """Context manager that hooks into transformer layers and captures
    per-layer hidden states across all forward passes (e.g. during generate()).

    Args:
        model: The causal LM model.
        capture_attn_proj: If True, also capture the output of each layer's
            attention output projection.
        capture_ffn_down: If True, also capture the output of each layer's
            feed-forward down projection.

    Usage::

        with ActivationCapture(model, capture_attn_proj=True, capture_ffn_down=True) as cap:
            output = model.generate(input_ids, max_new_tokens=128)

        cap.step_hidden_states[step][layer]   -> block output tensor
        cap.step_attn_proj[step][layer]       -> attn o_proj output tensor
        cap.step_ffn_down[step][layer]        -> mlp down_proj output tensor

        Step 0 = prompt prefill, steps 1..N = each generated token.
    """

    def __init__(
        self,
        model: nn.Module,
        capture_attn_proj: bool = False,
        capture_ffn_down: bool = False,
    ):
        self.model = model
        self._hooks: list[torch.utils.hooks.RemovableHook] = []
        self._layers = _get_layers(model)
        self._num_layers = len(self._layers)
        self.capture_attn_proj = capture_attn_proj
        self.capture_ffn_down = capture_ffn_down

        self._buf_block: list[torch.Tensor] = []
        self.step_hidden_states: list[list[torch.Tensor]] = []

        self._buf_attn: list[torch.Tensor] = []
        self.step_attn_proj: list[list[torch.Tensor]] = []

        self._buf_ffn: list[torch.Tensor] = []
        self.step_ffn_down: list[list[torch.Tensor]] = []

    @staticmethod
    def _extract(output):
        return (output[0] if isinstance(output, tuple) else output).detach().clone()

    def _block_hook(self, module, input, output):
        self._buf_block.append(self._extract(output))
        if len(self._buf_block) == self._num_layers:
            self.step_hidden_states.append(self._buf_block)
            self._buf_block = []
            if self.capture_attn_proj:
                self.step_attn_proj.append(self._buf_attn)
                self._buf_attn = []
            if self.capture_ffn_down:
                self.step_ffn_down.append(self._buf_ffn)
                self._buf_ffn = []

    def _attn_hook(self, module, input, output):
        self._buf_attn.append(self._extract(output))

    def _ffn_hook(self, module, input, output):
        self._buf_ffn.append(self._extract(output))

    def __enter__(self):
        for layer in self._layers:
            if self.capture_attn_proj:
                self._hooks.append(
                    _get_attn_proj(layer).register_forward_hook(self._attn_hook)
                )
            if self.capture_ffn_down:
                self._hooks.append(
                    _get_ffn_down(layer).register_forward_hook(self._ffn_hook)
                )
            # block hook must be last so sub-component buffers are ready
            self._hooks.append(layer.register_forward_hook(self._block_hook))
        return self

    def to_cpu(self):
        """Bulk-transfer all captured tensors from GPU to CPU in one pass."""
        def _move(steps):
            return [[t.cpu() for t in step] for step in steps]

        self.step_hidden_states = _move(self.step_hidden_states)
        if self.capture_attn_proj:
            self.step_attn_proj = _move(self.step_attn_proj)
        if self.capture_ffn_down:
            self.step_ffn_down = _move(self.step_ffn_down)

    def __exit__(self, *args):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self.to_cpu()

