from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from sparsify import Sae, SaeConfig


def load_encoder(
    directory: str | Path, hookpoint: str, input_policy: dict, device: str = "cpu"
) -> Sae:
    """Validate the feature hook and load the frozen encoder."""
    directory = Path(directory)
    info = json.loads((directory / "artifact.json").read_text(encoding="utf-8"))
    if info["hookpoint"] != hookpoint:
        raise ValueError("encoder hookpoint mismatch")
    if info["input_policy"] != input_policy or info["artifact_type"] != "encoder_only":
        raise ValueError("encoder input/preprocessing policy mismatch")
    cfg = json.loads((directory / "cfg.json").read_text(encoding="utf-8"))
    d_in = cfg.pop("d_in")
    encoder = Sae(d_in, SaeConfig.from_dict(cfg), device=device, dtype=torch.float32, decoder=False)
    state = load_file(str(directory / "sae.safetensors"), device="cpu")
    if set(state) != {"encoder.weight", "encoder.bias", "b_dec"} or any(
        (t.dtype != torch.float32 for t in state.values())
    ):
        raise ValueError("expected three FP32 inference tensors")
    encoder.load_state_dict(state, strict=True)
    return encoder.eval()


@torch.no_grad()
def sample_feature(encoder: Sae, activations: torch.Tensor, token_batch_size: int) -> torch.Tensor:
    if (
        activations.ndim != 2
        or activations.shape[1] != encoder.d_in
        or (not len(activations))
        or (token_batch_size < 1)
    ):
        raise ValueError("invalid token activations or batch size")
    if not torch.isfinite(activations).all():
        raise ValueError("nonfinite activations")
    feature = torch.zeros(encoder.num_latents, device=encoder.device, dtype=torch.float32)
    for chunk in activations.split(token_batch_size):
        encoded = encoder.encode(chunk.to(encoder.device, dtype=torch.float32))
        feature.scatter_add_(0, encoded.top_indices.flatten(), encoded.top_acts.float().flatten())
    return feature / len(activations)
