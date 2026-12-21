from __future__ import annotations

import importlib.metadata
import json
import math
import os
import random
import time
import traceback
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .adapters import SampleRejected, VlmAdapter
from .data import load_dataset
from .export import export_encoder, model_identity
from .model import build_sae


def plot_metrics(output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = [
        json.loads(line)
        for line in (output / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train = [item for item in records if item["event"] == "train"]
    validation = [item for item in records if item["event"] == "validation"]
    fig, axes = plt.subplots(3, 2, figsize=(12, 11))
    for ax, key in zip(
        axes.flat,
        ["fvu", "grad_norm", "lr", "inactive_since_start_fraction", "tokens_per_second", "tokens"],
    ):
        ax.plot(
            [item["step"] for item in train],
            [item[key] for item in train],
            linewidth=0.7,
            label="train",
        )
        if key == "fvu" and validation:
            ax.plot(
                [item["step"] for item in validation],
                [item["fvu"] for item in validation],
                marker="o",
                label="validation",
            )
            best = min(validation, key=lambda item: item["fvu"])
            ax.scatter([best["step"]], [best["fvu"]], marker="*", s=100, label="best")
            ax.legend()
        ax.set(xlabel="Step", ylabel=key)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    try:
        fig.savefig(output / "curves.png", dpi=160)
    finally:
        plt.close(fig)


def estimate_steps(
    dataset: list[dict], adapter: VlmAdapter, config: dict, rank: int, world: int, output: Path
) -> int:
    counts = {}
    for index in range(rank, len(dataset), world):
        try:
            batch = adapter.prepare(dataset[index])
            counts[index] = int(batch["attention_mask"].sum().item())
            del batch
        except SampleRejected as error:
            counts[index] = 0
            append_json(
                output / f"budget-rank{rank}.jsonl",
                {"id": dataset[index]["id"], "reason": str(error)},
            )

    reports = [None] * world
    dist.all_gather_object(reports, counts)
    counts = {index: count for report in reports for index, count in report.items()}
    totals = [0] * world
    for epoch in range(int(config["max_epochs"])):
        order = list(range(len(dataset)))
        random.Random(int(config["seed"]) + epoch).shuffle(order)
        for worker in range(world):
            totals[worker] += sum((counts[index] for index in order[worker::world]))
    steps = max((math.ceil(total / int(config["token_batch_size"])) for total in totals))
    if not steps:
        raise ValueError("no usable training tokens in budget scan")
    if rank == 0:
        (output / "budget.json").write_text(
            json.dumps(
                {
                    "steps": steps,
                    "tokens_per_rank": totals,
                    "tokens_per_record": [counts[index] for index in range(len(dataset))],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return steps


def append_json(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def global_stats(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    count = x.new_tensor(float(len(x)))
    total = x.sum(0)
    if dist.is_initialized():
        dist.all_reduce(count)
        dist.all_reduce(total)
    n = int(count.item())
    if not n:
        return (total, count, 0)
    mean = total / count
    variance = (x - mean).square().sum()
    if dist.is_initialized():
        dist.all_reduce(variance)
    return (mean, variance.clamp_min(1e-12), n)


def merge_moments(left: tuple, right: tuple) -> tuple:
    na, ma, va = left
    nb, mb, vb = right
    if not na:
        return right
    if not nb:
        return left
    delta = mb - ma
    return (
        na + nb,
        ma + delta * (nb / (na + nb)),
        va + vb + delta.square() * (na * nb / (na + nb)),
    )


class ActivationStream:

    def __init__(
        self,
        dataset: list[dict],
        adapter: VlmAdapter,
        config: dict,
        rank: int,
        world: int,
        events: Path,
    ):
        self.dataset, self.adapter, self.config = (dataset, adapter, config)
        self.rank, self.world, self.events = (rank, world, events)
        self.epoch, self.cursor = (0, 0)
        self.generator = torch.Generator().manual_seed(int(config["seed"]) + rank)
        self.buffer = torch.empty((0, adapter.d_in), dtype=torch.float32)
        self.order = self.make_order()

    def make_order(self) -> list[int]:
        order = list(range(len(self.dataset)))
        random.Random(int(self.config["seed"]) + self.epoch).shuffle(order)
        return order[self.rank :: self.world]

    def next_batch(self) -> torch.Tensor | None:
        size = int(self.config["token_batch_size"])
        if len(self.buffer) < size:
            chunks = [self.buffer]
            count = len(self.buffer)
            while count < int(self.config["buffer_tokens"]) and self.epoch < int(
                self.config["max_epochs"] or self.config["max_steps"]
            ):
                if self.cursor >= len(self.order):
                    self.epoch += 1
                    self.cursor = 0
                    self.order = self.make_order()
                    continue
                record = self.dataset[self.order[self.cursor]]
                self.cursor += 1
                started = time.monotonic()
                try:
                    values, report = self.adapter.extract(record)
                except SampleRejected as error:
                    append_json(
                        self.events, {"event": "excluded", "id": record["id"], "reason": str(error)}
                    )
                    continue
                append_json(
                    self.events, dict(report, event="forward", seconds=time.monotonic() - started)
                )
                chunks.append(values)
                count += len(values)
            self.buffer = torch.cat(chunks, dim=0)
        if not len(self.buffer):
            return None
        permutation = torch.randperm(len(self.buffer), generator=self.generator)
        batch = self.buffer[permutation[:size]]
        self.buffer = self.buffer[permutation[size:]]
        return batch


def evaluate(
    sae,
    adapter: VlmAdapter,
    dataset: list[dict],
    config: dict,
    rank: int,
    world: int,
    output: Path,
    step: int,
) -> dict:
    """Score each request once and return one mean per task."""
    moments = (
        0,
        torch.zeros(adapter.d_in, dtype=torch.float64),
        torch.zeros(adapter.d_in, dtype=torch.float64),
    )
    sse = 0.0
    records = 0
    for index in range(rank, len(dataset), world):
        record = dataset[index]
        values, _ = adapter.extract(record)
        record_sse = 0.0
        for chunk in values.split(int(config["token_batch_size"])):
            x = chunk.to(adapter.device)
            encoded = sae.encode(x)
            reconstructed = sae.decode(encoded.top_acts, encoded.top_indices).cpu().double()
            cpu = chunk.double()
            error = float((reconstructed - cpu).square().sum())
            sse += error
            record_sse += error
            mean = cpu.mean(0)
            moments = merge_moments(moments, (len(cpu), mean, (cpu - mean).square().sum(0)))
        records += 1
        append_json(
            output / f"validation-rank{rank}.jsonl",
            {"step": step, "id": record["id"], "tokens": len(values), "sse": record_sse},
        )
    reports = [None] * world
    dist.all_gather_object(reports, {"moments": moments, "sse": sse, "records": records})
    combined = (
        0,
        torch.zeros(adapter.d_in, dtype=torch.float64),
        torch.zeros(adapter.d_in, dtype=torch.float64),
    )
    for report in reports:
        combined = merge_moments(combined, report["moments"])
    records = sum((report["records"] for report in reports))
    variance = float(combined[2].sum())
    if (
        records != config["validation_size"]
        or not combined[0]
        or variance <= 0
        or (not math.isfinite(variance))
        or (not math.isfinite(sum((report["sse"] for report in reports))))
    ):
        raise ValueError(
            "validation must cover the configured records and have positive finite variance"
        )
    return {
        "fvu": sum((report["sse"] for report in reports)) / variance,
        "tokens": combined[0],
        "records": records,
    }


def run_worker(
    config: dict,
    task: dict,
    data_root: Path,
    output: Path,
    destination: Path,
    device: torch.device,
    rank: int,
    world: int,
) -> None:
    """Train a fresh encoder and export the best validation state."""
    torch.manual_seed(int(config["seed"]))
    random.seed(int(config["seed"]))
    loaded_at = time.monotonic()
    adapter = VlmAdapter(task, config, device)
    model_load_seconds = time.monotonic() - loaded_at
    data_loaded_at = time.monotonic()
    train_data, val_data = load_dataset(Path(config["source_json"]), data_root)
    data_load_seconds = time.monotonic() - data_loaded_at
    if len(val_data) != config["validation_size"]:
        raise ValueError("validation record count differs from validation_size")
    policy = {
        key: config[key]
        for key in [
            "include_answers",
            "max_pixels",
            "max_dynamic_patch",
            "max_length",
            "attn_implementation",
        ]
    }
    policy.update(
        processor_use_fast=adapter.family != "internvl2_5",
        processor_class=type(adapter.processor).__name__,
    )
    metadata = {
        "model_name": task["name"],
        "model_path": task["model_path"],
        "adapter": task["adapter"],
        "model_identity": model_identity(Path(task["model_path"])),
        "hookpoint": adapter.hookpoint,
        "input_policy": policy,
        "d_in": adapter.d_in,
        "world_size": world,
        "versions": {
            name: importlib.metadata.version(name)
            for name in [
                "torch",
                "torch-npu",
                "transformers",
                "eai-sparsify",
                "numpy",
                "Pillow",
                "tokenizers",
                "safetensors",
                "einops",
            ]
        },
        "sae_dtype": "float32",
        "vlm_dtype": "bfloat16",
        "decoder_implementation": "scatter_matmul",
    }
    if adapter.family == "internvl2_5":
        metadata["versions"].update(
            {name: importlib.metadata.version(name) for name in ["timm", "sentencepiece"]}
        )
    metadata.update(
        device_name=torch.npu.get_device_name(device),
        model_load_seconds=model_load_seconds,
        data_load_seconds=data_load_seconds,
    )
    torch.manual_seed(int(config["seed"]))
    sae = build_sae(adapter.d_in, config["sae"], device)
    budget_started = time.monotonic()
    total_steps = (
        estimate_steps(train_data, adapter, config, rank, world, output)
        if config["max_steps"] is None
        else int(config["max_steps"])
    )
    metadata["resolved_max_steps"] = total_steps
    metadata["budget_scan_seconds"] = time.monotonic() - budget_started

    lr = config["learning_rate"]
    optimizer = torch.optim.Adam(sae.parameters(), lr=float(lr), foreach=False)
    metadata["optimizer"] = {
        "lr": lr,
        "betas": list(optimizer.defaults["betas"]),
        "weight_decay": optimizer.defaults["weight_decay"],
        "eps": optimizer.defaults["eps"],
    }
    warmup = math.ceil(total_steps * float(config["warmup_ratio"]))
    metadata["warmup_steps"] = warmup
    if rank == 0:
        (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    def multiplier(index: int) -> float:
        if index < warmup:
            return (index + 1) / warmup
        return max(0.0, (total_steps - index) / max(1, total_steps - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    stream = ActivationStream(
        train_data, adapter, config, rank, world, output / f"samples-rank{rank}.jsonl"
    )

    step, tokens, best_fvu = (0, 0, float("inf"))
    fired = torch.zeros(sae.num_latents, dtype=torch.int32, device=device)

    started = time.monotonic()
    initial_tokens = tokens
    initial_step = step
    cpu = stream.next_batch() if step < total_steps else None
    x = cpu.to(device) if cpu is not None else torch.empty((0, adapter.d_in), device=device)
    mean, variance, count = global_stats(x)
    if count:
        sae.b_dec.data.copy_(mean)
    wrapped = DistributedDataParallel(sae, device_ids=[device.index])
    last_eval = -1

    def validate_and_save_best() -> None:
        nonlocal best_fvu, last_eval
        validation = evaluate(sae, adapter, val_data, config, rank, world, output, step)
        last_eval = step
        if rank == 0:
            append_json(output / "metrics.jsonl", dict(validation, event="validation", step=step))
            plot_metrics(output)
        if validation["fvu"] < best_fvu:
            best_fvu = validation["fvu"]
            if rank == 0:
                sae.save_to_disk(output / "best")
                (output / "best" / "selection.json").write_text(
                    json.dumps(dict(validation, step=step)), encoding="utf-8"
                )
        dist.barrier()

    while step < total_steps and count:
        optimizer.zero_grad(set_to_none=True)
        used_lr = optimizer.param_groups[0]["lr"]
        result = wrapped(
            x if len(x) else torch.zeros((1, adapter.d_in), device=device), total_variance=variance
        )
        objective = result.fvu * (world if len(x) else 0)
        if not torch.isfinite(objective):
            raise ValueError("nonfinite SAE loss")
        objective.backward()
        sae.remove_gradient_parallel_to_decoder_directions()
        gradient = torch.nn.utils.clip_grad_norm_(
            sae.parameters(), float(config["max_grad_norm"]), error_if_nonfinite=True, foreach=False
        )
        optimizer.step()
        sae.set_decoder_norm_to_unit_norm()
        scheduler.step()
        active = torch.zeros_like(fired)
        if len(x):
            active[result.latent_indices[result.latent_acts > 0].flatten()] = 1
        dist.all_reduce(active, op=dist.ReduceOp.MAX)
        fired = torch.maximum(fired, active)
        tokens += count
        step += 1
        loss = result.fvu.detach().clone() * (1 if len(x) else 0)
        dist.all_reduce(loss)
        if rank == 0:
            elapsed = time.monotonic() - started
            append_json(
                output / "metrics.jsonl",
                {
                    "event": "train",
                    "step": step,
                    "tokens": tokens,
                    "fvu": float(loss),
                    "grad_norm": float(gradient),
                    "lr": used_lr,
                    "inactive_since_start_fraction": float((fired == 0).float().mean()),
                    "wall_seconds": elapsed,
                    "tokens_per_second": (tokens - initial_tokens) / max(elapsed, 1e-06),
                },
            )
            if step == 1 or step % config["eval_every"] == 0 or step == total_steps:
                fraction = step / total_steps
                bar = "#" * int(20 * fraction) + "-" * (20 - int(20 * fraction))
                eta = elapsed / max(step - initial_step, 1) * (total_steps - step)
                print(
                    f"[{bar}] {fraction:.1%} step={step}/{total_steps} tokens={tokens} fvu={float(loss):.5f} elapsed={elapsed:.0f}s eta={eta:.0f}s",
                    flush=True,
                )
        if step % int(config["eval_every"]) == 0 or step == total_steps:
            validate_and_save_best()

        if step < total_steps:
            cpu = stream.next_batch()
            x = cpu.to(device) if cpu is not None else torch.empty((0, adapter.d_in), device=device)
            _, variance, count = global_stats(x)
    if not step:
        raise ValueError("no usable training tokens")
    if last_eval != step:
        validate_and_save_best()

    dist.barrier()
    if rank == 0:
        selection = json.loads((output / "best" / "selection.json").read_text(encoding="utf-8"))
        export_encoder(output / "best", destination, dict(metadata, selection=selection))
        (output / "result.json").write_text(
            json.dumps(
                {
                    "steps": step,
                    "tokens": tokens,
                    "best_fvu": best_fvu,
                    "encoder": str(destination),
                    "stop": (
                        ("epoch_budget" if config["max_steps"] is None else "step_limit")
                        if step == total_steps
                        else "data_exhausted"
                    ),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"Completed step={step}/{total_steps} tokens={tokens} best_fvu={best_fvu:.6f}",
            flush=True,
        )
    dist.barrier()


def main() -> None:
    __import__("torch_npu")
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    output = Path(os.environ["AUTOSELECTION_VL_SAE_OUTPUT"])
    torch.npu.set_device(local_rank)
    device = torch.device("npu", local_rank)
    dist.init_process_group("hccl")
    try:
        config = json.loads(
            Path(os.environ["AUTOSELECTION_VL_SAE_CONFIG"]).read_text(encoding="utf-8")
        )
        task = next(
            (
                task
                for task in config["tasks"]
                if task["name"] == os.environ["AUTOSELECTION_VL_SAE_TASK"]
            )
        )
        run_worker(
            config,
            task,
            Path(os.environ["AUTOSELECTION_VL_SAE_DATA"]),
            output,
            Path(os.environ["AUTOSELECTION_VL_SAE_EXPORT"]),
            device,
            rank,
            world,
        )
    except Exception:
        (output / f"error-rank{rank}.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
