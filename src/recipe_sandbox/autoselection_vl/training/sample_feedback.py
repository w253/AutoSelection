import json
import math
import os
from collections import defaultdict
from pathlib import Path
from types import MethodType

import torch
from swift.callbacks import callbacks_map
from transformers import TrainerCallback


def token_loss_statistics(logits, labels, chunk_size):
    """Accumulate per-sample loss over supervised next-token targets."""
    statistics = []
    with torch.no_grad():
        for row in range(labels.shape[0]):
            targets = labels[row, 1:]
            scores = logits[row, :-1].detach()
            total = torch.zeros((), device=scores.device, dtype=torch.float32)
            for start in range(0, targets.shape[0], chunk_size):
                total += torch.nn.functional.cross_entropy(
                    scores[start : start + chunk_size].float(),
                    targets[start : start + chunk_size],
                    ignore_index=-100,
                    reduction="sum",
                )
            statistics.append((total.item(), int((targets != -100).sum().item())))
    return statistics


class SampleFeedbackCallback(TrainerCallback):

    def __init__(self, trainer):
        self.trainer = trainer
        self.epoch = 1
        self.totals = defaultdict(lambda: [0.0, 0])
        self.path = (
            Path(trainer.args.output_dir)
            / "sample_feedback"
            / f"rank-{trainer.args.process_index}.jsonl"
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        original = trainer.compute_loss
        callback = self

        def compute_loss(instance, model, inputs, return_outputs=False, **kwargs):
            sample_ids = inputs.get("channel")
            labels = inputs["labels"]
            loss, outputs = original(model, inputs, return_outputs=True, **kwargs)
            if model.training:
                stats = token_loss_statistics(
                    outputs.logits, labels, int(os.environ["AUTOSELECTION_VL_LOSS_CHUNK_SIZE"])
                )
                for sample_id, (total, tokens) in zip(sample_ids, stats, strict=True):
                    if tokens:
                        entry = callback.totals[sample_id]
                        entry[0] += total
                        entry[1] += tokens
            return (loss, outputs) if return_outputs else loss

        trainer.compute_loss = MethodType(compute_loss, trainer)

    def on_epoch_begin(self, args, state, control, **kwargs):
        self.epoch = math.floor((state.epoch or 0) + 1e-08) + 1

    def on_epoch_end(self, args, state, control, **kwargs):
        with self.path.open("a", encoding="utf-8") as stream:
            for sample_id, (total, tokens) in sorted(self.totals.items()):
                stream.write(
                    json.dumps(
                        dict(sample_id=sample_id, epochs=self.epoch, loss_sum=total, tokens=tokens)
                    )
                    + "\n"
                )
        self.totals.clear()


callbacks_map["autoselection_vl_sample_feedback"] = SampleFeedbackCallback
