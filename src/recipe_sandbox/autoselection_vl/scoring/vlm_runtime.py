from __future__ import annotations

import gc
import importlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

from .language_metrics import assistant_nll_from_logits, assistant_varentropy_from_logits
from .metric_inputs import MetricConversation, answer_only_conversation, qwen_dialog
from .records import MeanStatistic, SparseFeatureRow
from .sae_encoding import encode_sample_sae_feature


class SequenceTooLongError(ValueError):

    def __init__(self, sample_id: str, length: int, limit: int):
        self.sample_id, self.length, self.limit = (sample_id, length, limit)
        super().__init__(f"{sample_id}: {length} tokens exceed {limit}")

    def __reduce__(self):
        return (type(self), (self.sample_id, self.length, self.limit))


class _StopAfterHook(Exception):
    pass


@dataclass(frozen=True)
class LanguageMetricResult:
    conditional_nll: MeanStatistic
    answer_only_nll: MeanStatistic
    varentropy: MeanStatistic


def _sum_statistics(values: Sequence[MeanStatistic]) -> MeanStatistic:
    if not values:
        raise ValueError("Missing statistics")
    return MeanStatistic(
        total=sum((value.total for value in values)), count=sum((value.count for value in values))
    )


def _find_subsequence(values: Sequence[int], needle: Sequence[int], start: int) -> int:
    if not needle:
        raise ValueError("Empty token sequence")
    for position in range(start, len(values) - len(needle) + 1):
        if list(values[position : position + len(needle)]) == list(needle):
            return position
    return -1


def _hf_attention_implementation(value: str) -> str:
    mapping = {
        "eager": "eager",
        "sdpa": "sdpa",
        "flash_attn": "flash_attention_2",
        "flash_attention_2": "flash_attention_2",
    }
    if value not in mapping:
        raise ValueError("Unsupported attention: {}".format(value))
    return mapping[value]


def assistant_content_spans(
    input_ids: Sequence[int],
    *,
    assistant_start_ids: Sequence[int],
    message_end_ids: Sequence[int],
    expected_segments: int,
) -> tuple[tuple[int, int], ...]:
    """Find supervised text spans using the tokenizer delimiters."""
    if expected_segments <= 0:
        raise ValueError("Expected assistant turns")
    ids = [int(value) for value in input_ids]
    starts = tuple((int(value) for value in assistant_start_ids))
    ends = tuple((int(value) for value in message_end_ids))
    if not starts or not ends:
        raise ValueError("Empty template boundary")
    spans = []
    cursor = 0
    while True:
        start = _find_subsequence(ids, starts, cursor)
        if start < 0:
            break
        content_start = start + len(starts)
        end = _find_subsequence(ids, ends, content_start)
        if end < 0:
            raise ValueError("Missing assistant end marker")
        if end <= content_start:
            raise ValueError("Empty assistant content")
        spans.append((content_start, end))
        cursor = end + len(ends)
    if len(spans) != expected_segments:
        raise ValueError("{} spans for {} answers".format(len(spans), expected_segments))
    return tuple(spans)


def prepare_qwen_inputs(
    processor, conversation: MetricConversation, *, qwen35=False, llava=False
) -> Dict[str, Any]:
    from PIL import Image

    processor_kwargs = {}
    if llava:
        from .llava_phi import render

        text = render(
            ((turn["role"], turn["content"]) for turn in conversation.messages),
            processor.tokenizer.bos_token,
        )
        processor_kwargs["add_special_tokens"] = False
    else:
        dialog = qwen_dialog(conversation)
        answer_only = qwen35 and len(dialog) == 1 and (dialog[0]["role"] == "assistant")
        if answer_only:
            dialog.insert(0, {"role": "user", "content": ""})
        text = processor.apply_chat_template(dialog, tokenize=False, add_generation_prompt=False)
        if answer_only:
            text = text[text.index("<|im_start|>assistant\n") :]
    opened = []
    try:
        for path in conversation.images:
            with Image.open(path) as source:
                opened.append(source.convert("RGB"))
        batch = dict(
            processor(
                text=[text],
                images=opened or None,
                return_tensors="pt",
                padding=False,
                **processor_kwargs,
            )
        )
    finally:
        for image in opened:
            image.close()
    return batch


class QwenMetricModel:

    def __init__(
        self,
        *,
        model_path: str | Path,
        device: str,
        dtype: str,
        max_pixels: int,
        max_length: int,
        attn_implementation: str,
        processor_use_fast: bool = True,
        expected_processor_class: str | None = None,
        hookpoint: str | None = None,
    ) -> None:
        import torch

        if str(device).startswith("npu"):
            importlib.import_module("torch_npu")
        torch_device = torch.device(device)
        if torch_device.type == "npu":
            torch.npu.set_device(torch_device)
        if dtype not in {"bfloat16", "float16", "float32"}:
            raise ValueError("Unsupported floating dtype")
        if (
            isinstance(max_pixels, bool)
            or not isinstance(max_pixels, int)
            or max_pixels <= 0
            or isinstance(max_length, bool)
            or (not isinstance(max_length, int))
            or (max_length <= 0)
        ):
            raise ValueError("Expected positive pixel and length limits")
        from transformers import AutoProcessor

        from .qwen_models import conditional_generation_class, use_tokenizer_template

        self.torch = torch
        self.model_path = Path(model_path).resolve()
        self.device = torch_device
        self.dtype_name = dtype
        self.max_pixels = max_pixels
        self.max_length = max_length
        resolved_attention = _hf_attention_implementation(attn_implementation)
        self.attn_implementation = resolved_attention
        kind = json.loads((self.model_path / "config.json").read_bytes())["model_type"]
        if kind == "llava":
            from .llava_phi import load_processor

            self.processor = load_processor(str(self.model_path), use_fast=processor_use_fast)
        else:
            self.processor = AutoProcessor.from_pretrained(
                str(self.model_path), max_pixels=max_pixels, use_fast=processor_use_fast
            )
        processor_class = type(self.processor).__name__
        if expected_processor_class is not None and processor_class != expected_processor_class:
            raise ValueError(
                "Expected processor {}, got {}".format(expected_processor_class, processor_class)
            )
        torch_dtype = getattr(torch, dtype)
        if kind == "qwen3_5":
            use_tokenizer_template(self.processor)
        self.model = conditional_generation_class(kind).from_pretrained(
            str(self.model_path),
            dtype=torch_dtype,
            attn_implementation=resolved_attention,
            low_cpu_mem_usage=True,
        )
        model_type = getattr(self.model.config, "model_type", None)
        self.model.requires_grad_(False).eval().to(self.device)
        self.model.config.use_cache = False
        self.image_token_id = int(self.model.config.image_token_id)
        self.hookpoint = hookpoint
        self.layer = None
        if hookpoint is not None:
            try:
                self.layer = self.model.get_submodule(hookpoint)
            except AttributeError as error:
                raise ValueError("Unknown hookpoint: {}".format(hookpoint)) from error
        assistant_header, message_end = ("<|im_start|>assistant\n", "<|im_end|>")
        if kind == "llava":
            from .llava_phi import MESSAGE_END, role_start

            assistant_header, message_end = (role_start("assistant"), MESSAGE_END)
        self._assistant_start_ids = tuple(
            self.processor.tokenizer.encode(assistant_header, add_special_tokens=False)
        )
        self._message_end_ids = tuple(
            self.processor.tokenizer.encode(message_end, add_special_tokens=False)
        )
        self._empty_thinking = (
            self.processor.tokenizer.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
            if kind == "qwen3_5"
            else []
        )
        if not self._assistant_start_ids or not self._message_end_ids:
            raise ValueError("Missing assistant delimiters")
        self.runtime_info = {
            "model_path": str(self.model_path),
            "model_class": type(self.model).__name__,
            "model_type": model_type,
            "processor_class": processor_class,
            "processor_use_fast": bool(processor_use_fast),
            "device": str(self.device),
            "dtype": dtype,
            "max_pixels": max_pixels,
            "max_length": max_length,
            "configured_attn_implementation": attn_implementation,
            "attn_implementation": resolved_attention,
            "assistant_mask": (
                "phi_template_content_boundaries_v1"
                if kind == "llava"
                else "qwen_template_content_boundaries_v1"
            ),
            "hookpoint": hookpoint,
        }

    def close(self) -> None:
        torch = self.torch
        model = getattr(self, "model", None)
        processor = getattr(self, "processor", None)
        self.layer = None
        if model is not None:
            del self.model
        if processor is not None:
            del self.processor
        del model
        del processor
        gc.collect()
        if self.device.type == "npu" and hasattr(torch, "npu"):
            torch.npu.empty_cache()
        elif self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _prepare_batch(
        self, conversation: MetricConversation, *, enforce_length=True
    ) -> Dict[str, Any]:
        kind = self.model.config.model_type
        batch = prepare_qwen_inputs(
            self.processor, conversation, qwen35=kind == "qwen3_5", llava=kind == "llava"
        )
        input_ids = batch.get("input_ids")
        attention_mask = batch.get("attention_mask")
        if (
            input_ids is None
            or attention_mask is None
            or input_ids.ndim != 2
            or (tuple(input_ids.shape) != tuple(attention_mask.shape))
            or (input_ids.shape[0] != 1)
        ):
            raise ValueError("Invalid processor output")
        if enforce_length and input_ids.shape[1] > self.max_length:
            raise SequenceTooLongError(
                conversation.sample_id, int(input_ids.shape[1]), self.max_length
            )
        visual_tokens = int((input_ids[0] == self.image_token_id).sum().item())
        if conversation.images and visual_tokens <= 0:
            raise ValueError("Missing visual tokens")
        if not conversation.images and visual_tokens:
            raise ValueError("Unexpected image tokens")
        result = {}
        for key, value in batch.items():
            if not isinstance(value, self.torch.Tensor):
                continue
            target_dtype = (
                getattr(self.torch, self.dtype_name) if key == "pixel_values" else value.dtype
            )
            result[key] = value.to(device=self.device, dtype=target_dtype)
        return result

    def _assistant_mask(self, input_ids, *, expected_segments: int):
        ids = [int(value) for value in input_ids[0].detach().cpu().tolist()]
        mask = self.torch.zeros_like(input_ids, dtype=self.torch.bool)
        spans = assistant_content_spans(
            ids,
            assistant_start_ids=self._assistant_start_ids,
            message_end_ids=self._message_end_ids,
            expected_segments=expected_segments,
        )
        for content_start, end in spans:
            empty = self._empty_thinking
            if empty and ids[content_start : content_start + len(empty)] == empty:
                content_start += len(empty)
            mask[0, content_start:end] = True
        return mask

    def _forward(self, batch):
        return self.model(**batch, use_cache=False)

    def extract_activations(self, conversation: MetricConversation):
        if self.layer is None or self.hookpoint is None:
            raise ValueError("Missing hookpoint")
        batch = self._prepare_batch(conversation)
        captured = None

        def capture(module, inputs, output) -> None:
            nonlocal captured
            captured = (output[0] if isinstance(output, (tuple, list)) else output).detach()
            raise _StopAfterHook()

        handle = self.layer.register_forward_hook(capture)
        try:
            with self.torch.no_grad():
                try:
                    self._forward(batch)
                except _StopAfterHook:
                    pass
        finally:
            handle.remove()
        if (
            captured is None
            or captured.ndim != 3
            or tuple(captured.shape[:2]) != tuple(batch["input_ids"].shape)
        ):
            raise ValueError("Misaligned activations")
        attention_mask = batch["attention_mask"][0].bool()
        activations = captured[0][attention_mask].float().cpu()
        if not len(activations) or not bool(self.torch.isfinite(activations).all().item()):
            raise ValueError("Empty or nonfinite activations")
        return activations

    def language_statistics(
        self, conversation: MetricConversation, *, varentropy_token_chunk_size: int
    ) -> LanguageMetricResult:
        if not conversation.answers:
            raise ValueError("Missing assistant answer")
        batch = self._prepare_batch(conversation)
        assistant_mask = self._assistant_mask(
            batch["input_ids"], expected_segments=len(conversation.answers)
        )
        with self.torch.no_grad():
            outputs = self._forward(batch)
        logits = outputs.logits[0, :-1]
        target_ids = batch["input_ids"][0, 1:]
        target_mask = assistant_mask[0, 1:]
        conditional = assistant_nll_from_logits(logits, target_ids, target_mask)
        varentropy = assistant_varentropy_from_logits(
            logits, target_ids, target_mask, token_chunk_size=varentropy_token_chunk_size
        )
        answer_statistics = []
        for position, answer in enumerate(conversation.answers):
            answer_conversation = answer_only_conversation(answer, position)
            answer_batch = self._prepare_batch(answer_conversation)
            answer_mask = self._assistant_mask(answer_batch["input_ids"], expected_segments=1)
            with self.torch.no_grad():
                answer_outputs = self._forward(answer_batch)
            answer_statistics.append(
                assistant_nll_from_logits(
                    answer_outputs.logits[0, :-1],
                    answer_batch["input_ids"][0, 1:],
                    answer_mask[0, 1:],
                )
            )
            del answer_outputs
        del outputs
        return LanguageMetricResult(
            conditional_nll=conditional,
            answer_only_nll=_sum_statistics(answer_statistics),
            varentropy=varentropy,
        )


def metric_model(model_path, *, adapter=None, max_dynamic_patch=None, **kwargs):
    """Match the model family to its metric and encoder adapters."""
    import json

    metadata = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8"))
    kind = metadata.get("model_type")
    if kind in {"qwen2_5_vl", "qwen2_5_vl_text", "qwen3_5", "llava"}:
        family = "qwen2_5_vl" if kind == "qwen2_5_vl_text" else kind
        cls = QwenMetricModel
    elif kind in {"gemma3", "phi3_v"}:
        from .swift_vlm import SwiftVlmMetricModel

        family, cls = (kind, SwiftVlmMetricModel)
        kwargs["family"] = kind
    elif kind == "internvl_chat":
        from .internvl import InternVLMetricModel

        family = "internvl2_5"
        cls = InternVLMetricModel
        kwargs["max_dynamic_patch"] = max_dynamic_patch
    else:
        raise ValueError(f"Unsupported VLM model_type: {kind}")
    if adapter is not None and adapter != family:
        raise ValueError(f"Model family {family} does not match SAE adapter {adapter}")
    return cls(model_path=model_path, **kwargs)


class SaeFeatureRuntime:

    def __init__(
        self,
        *,
        model_path: str | Path,
        artifact,
        device: str,
        dtype: str,
        token_batch_size: int,
        sample_top_k: int,
        max_length: int | None = None,
    ) -> None:
        from .sae_loader import load_encoder

        metadata = artifact.metadata
        policy = metadata["input_policy"]
        required_policy = {
            "include_answers",
            "max_pixels",
            "max_dynamic_patch",
            "max_length",
            "attn_implementation",
            "processor_use_fast",
            "processor_class",
        }
        if set(policy) != required_policy:
            raise ValueError("Incompatible encoder policy")
        if policy["include_answers"] is not True:
            raise ValueError("Expected encoder trained with answers")
        if (
            isinstance(token_batch_size, bool)
            or not isinstance(token_batch_size, int)
            or token_batch_size <= 0
        ):
            raise ValueError("Expected a positive token batch size")
        artifact_limit = int(policy["max_length"])
        effective_limit = artifact_limit if max_length is None else min(artifact_limit, max_length)
        self.model_runtime = metric_model(
            model_path=model_path,
            device=device,
            dtype=dtype,
            adapter=metadata["adapter"],
            max_dynamic_patch=policy["max_dynamic_patch"],
            max_pixels=int(policy["max_pixels"]),
            max_length=effective_limit,
            attn_implementation=str(policy["attn_implementation"]),
            processor_use_fast=bool(policy["processor_use_fast"]),
            expected_processor_class=str(policy["processor_class"]),
            hookpoint=str(metadata["hookpoint"]),
        )
        self.encoder = load_encoder(
            artifact.directory, str(metadata["hookpoint"]), policy, device=device
        )
        self.artifact = artifact
        self.token_batch_size = token_batch_size
        self.sample_top_k = sample_top_k
        self.runtime_info = {
            **self.model_runtime.runtime_info,
            "artifact_path": str(artifact.directory),
            "artifact_type": metadata["artifact_type"],
            "artifact_dtype": metadata["dtype"],
            "pooling": metadata["pooling"],
            "sample_top_k": sample_top_k,
            "sae_dimension": int(self.encoder.num_latents),
            "token_batch_size": token_batch_size,
        }

    def close(self) -> None:
        if hasattr(self, "encoder"):
            del self.encoder
        self.model_runtime.close()

    def encode(self, conversation: MetricConversation) -> SparseFeatureRow:
        activations = self.model_runtime.extract_activations(conversation)
        return encode_sample_sae_feature(
            self.encoder,
            activations,
            sample_id=conversation.sample_id,
            token_batch_size=self.token_batch_size,
            sample_top_k=self.sample_top_k,
        )


class LanguageMetricRuntime:

    def __init__(
        self,
        *,
        model_path: str | Path,
        stage_config: Mapping[str, Any],
        device: str,
        varentropy_token_chunk_size: int,
    ) -> None:
        required = {"torch_dtype", "max_pixels", "max_length", "attn_impl"}
        missing = sorted(required - set(stage_config))
        if missing:
            raise ValueError("Missing training fields: {}".format(missing))
        if (
            isinstance(varentropy_token_chunk_size, bool)
            or not isinstance(varentropy_token_chunk_size, int)
            or varentropy_token_chunk_size <= 0
        ):
            raise ValueError("Invalid varentropy chunk")
        effective_max_length = int(stage_config["max_length"])
        if "max_completion_length" in stage_config:
            completion_length = int(stage_config["max_completion_length"])
            if completion_length <= 0:
                raise ValueError("Invalid completion length")
            effective_max_length += completion_length
        self.model_runtime = metric_model(
            model_path=model_path,
            device=device,
            dtype=str(stage_config["torch_dtype"]),
            max_dynamic_patch=stage_config.get("max_dynamic_patch"),
            max_pixels=int(stage_config["max_pixels"]),
            max_length=effective_max_length,
            attn_implementation=str(stage_config["attn_impl"]),
            processor_use_fast=True,
        )
        self.runtime_info = dict(self.model_runtime.runtime_info)
        self.varentropy_token_chunk_size = varentropy_token_chunk_size
        self.runtime_info["varentropy_token_chunk_size"] = varentropy_token_chunk_size
        self.runtime_info["configured_prompt_or_sequence_max_length"] = int(
            stage_config["max_length"]
        )
        self.runtime_info["configured_max_completion_length"] = stage_config.get(
            "max_completion_length"
        )

    def close(self) -> None:
        self.model_runtime.close()

    def compute(self, conversation: MetricConversation) -> LanguageMetricResult:
        return self.model_runtime.language_statistics(
            conversation, varentropy_token_chunk_size=self.varentropy_token_chunk_size
        )


QwenSaeFeatureRuntime = SaeFeatureRuntime
QwenLanguageMetricRuntime = LanguageMetricRuntime
