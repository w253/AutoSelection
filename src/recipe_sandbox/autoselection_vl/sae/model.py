from __future__ import annotations

import torch
from sparsify import Sae, SaeConfig


class NpuSae(Sae):

    def decode(self, top_acts: torch.Tensor, top_indices: torch.Tensor) -> torch.Tensor:
        if self.W_dec is None:
            raise RuntimeError("decoder required for reconstruction")
        dense = top_acts.new_zeros((top_acts.shape[0], self.num_latents))
        dense = dense.scatter(1, top_indices, top_acts)
        return dense @ self.W_dec + self.b_dec


def build_sae(d_in: int, config: dict, device: torch.device) -> NpuSae:
    width = d_in * int(config["expansion_factor"])
    k = int(config["k"])
    if d_in <= 0 or width < k or k <= 0:
        raise ValueError("invalid SAE dimensions or k")
    cfg = SaeConfig(
        activation="topk",
        expansion_factor=int(config["expansion_factor"]),
        num_latents=0,
        k=k,
        normalize_decoder=True,
        multi_topk=False,
        skip_connection=False,
        transcode=False,
    )
    return NpuSae(d_in, cfg, device=device, dtype=torch.float32)
