from __future__ import annotations

from .records import MeanStatistic


def _validate_aligned_tensors(logits, target_ids, assistant_mask) -> None:
    import torch

    if not all((isinstance(value, torch.Tensor) for value in (logits, target_ids, assistant_mask))):
        raise TypeError("Expected Torch tensors")
    if logits.ndim != 2 or logits.shape[0] <= 0 or logits.shape[1] <= 1:
        raise ValueError("Expected nonempty 2-D logits")
    if target_ids.ndim != 1 or assistant_mask.ndim != 1:
        raise ValueError("Expected 1-D targets and mask")
    if target_ids.shape[0] != logits.shape[0] or assistant_mask.shape[0] != logits.shape[0]:
        raise ValueError("Mismatched token positions")
    if logits.device != target_ids.device or logits.device != assistant_mask.device:
        raise ValueError("Inputs must share a device")
    if not logits.dtype.is_floating_point:
        raise ValueError("Expected floating logits")
    if target_ids.dtype == torch.bool or target_ids.dtype.is_floating_point:
        raise ValueError("Expected integer targets")
    if assistant_mask.dtype != torch.bool:
        raise ValueError("Expected a boolean mask")
    selected_targets = target_ids[assistant_mask]
    if selected_targets.numel() == 0:
        raise ValueError("No assistant tokens")
    if bool(((selected_targets < 0) | (selected_targets >= logits.shape[1])).any().item()):
        raise ValueError("Target outside vocabulary")


def assistant_nll_from_logits(logits, target_ids, assistant_mask) -> MeanStatistic:
    import torch

    _validate_aligned_tensors(logits, target_ids, assistant_mask)
    selected_logits = logits[assistant_mask].float()
    selected_targets = target_ids[assistant_mask].long()
    target_logits = selected_logits.gather(1, selected_targets[:, None]).squeeze(1)
    nll = torch.logsumexp(selected_logits, dim=1) - target_logits
    if not bool(torch.isfinite(nll).all().item()) or bool((nll < 0).any().item()):
        raise ValueError("Invalid assistant NLL")
    return MeanStatistic(float(nll.double().sum().item()), int(nll.numel()))


def assistant_varentropy_from_logits(
    logits, target_ids, assistant_mask, *, token_chunk_size: int
) -> MeanStatistic:
    import torch

    _validate_aligned_tensors(logits, target_ids, assistant_mask)
    if (
        isinstance(token_chunk_size, bool)
        or not isinstance(token_chunk_size, int)
        or token_chunk_size <= 0
    ):
        raise ValueError("Expected a positive chunk size")
    selected_logits = logits[assistant_mask]
    total = torch.zeros((), dtype=torch.float64, device="cpu")
    for chunk in selected_logits.split(token_chunk_size):
        log_probabilities = torch.log_softmax(chunk.float(), dim=-1)
        probabilities = log_probabilities.exp()
        surprisals = -log_probabilities
        entropy = (probabilities * surprisals).sum(dim=-1, keepdim=True)
        values = (probabilities * (surprisals - entropy).square()).sum(dim=-1)
        if not bool(torch.isfinite(values).all().item()) or bool((values < 0).any().item()):
            raise ValueError("Invalid assistant varentropy")
        total += values.detach().double().cpu().sum()
    return MeanStatistic(float(total.item()), int(selected_logits.shape[0]))
