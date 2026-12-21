from __future__ import annotations

from .records import SparseFeatureRow


def encode_sample_sae_feature(
    encoder, activations, *, sample_id: str, token_batch_size: int, sample_top_k: int
) -> SparseFeatureRow:
    """Pool token activations and retain the strongest positive features."""
    import torch

    from .sae_loader import sample_feature

    if not isinstance(sample_id, str) or not sample_id or sample_id != sample_id.strip():
        raise ValueError("Invalid sample ID")
    feature = sample_feature(encoder, activations, token_batch_size=token_batch_size)
    if feature.ndim != 1 or feature.numel() <= 0:
        raise ValueError("Expected nonempty feature vector")
    count = min(sample_top_k, int(feature.numel()))
    values, indices = torch.topk(feature.float(), k=count, largest=True, sorted=True)
    positive = values > 0
    values = values[positive]
    indices = indices[positive]
    if values.numel() == 0 or not bool(torch.isfinite(values).all().item()):
        raise ValueError("Expected positive finite activations")
    return SparseFeatureRow(
        sample_id=sample_id,
        indices=tuple((int(index) for index in indices.detach().cpu().tolist())),
        values=tuple((float(value) for value in values.detach().cpu().tolist())),
    )
