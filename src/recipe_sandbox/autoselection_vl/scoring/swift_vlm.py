from pathlib import Path

import torch

from .vlm_runtime import QwenMetricModel, SequenceTooLongError

MODEL_TYPES = {"gemma3": "gemma3_vision", "phi3_v": "phi3_vision"}


def role_markers(kind):
    if kind == "gemma3":
        return ("<start_of_turn>user\n", "<start_of_turn>model\n", "<end_of_turn>")
    return ("<|user|>\n", "<|assistant|>\n", "<|end|>")


def visual_mask(kind, ids, image_token):
    return ids < 0 if kind == "phi3_v" else ids == image_token


def load_runtime(path, kind, dtype, device):
    from swift import get_model_processor, get_template

    model, processor = get_model_processor(
        str(path),
        model_type=MODEL_TYPES[kind],
        attn_impl="eager",
        torch_dtype=dtype,
        device_map={"": str(device)},
        download_model=False,
    )
    template = get_template(processor, template_type=MODEL_TYPES[kind], max_length=2**31 - 1)
    template.set_mode("train")
    return (model, processor, template)


def encode(template, kind, turns, images):
    tokenizer = template.tokenizer
    if len(turns) == 1 and turns[0]["role"] == "assistant":
        _, start, end = role_markers(kind)
        return dict(tokenizer(start + turns[0]["content"] + end, return_tensors="pt"))
    encoded = template.encode({"messages": list(turns), "images": list(images)})
    batch = template.data_collator([encoded])
    return {
        key: value
        for key, value in batch.items()
        if key in {"input_ids", "attention_mask", "pixel_values", "image_sizes", "token_type_ids"}
    }


class SwiftVlmMetricModel(QwenMetricModel):

    def __init__(
        self,
        *,
        model_path,
        device,
        dtype,
        max_length,
        expected_processor_class=None,
        hookpoint=None,
        family,
        **kwargs,
    ):
        if str(device).startswith("npu"):
            __import__("torch_npu")
            torch.npu.set_device(device)
        self.torch, self.device = (torch, torch.device(device))
        self.dtype_name, self.max_length = (dtype, max_length)
        self.model, self.processor, self.template = load_runtime(
            model_path, family, getattr(torch, dtype), device
        )
        self.model.requires_grad_(False).eval()
        self.image_token_id = -1 if family == "phi3_v" else self.model.config.image_token_id
        self.hookpoint = hookpoint
        self.layer = self.model.get_submodule(hookpoint) if hookpoint else None
        _, header, end = role_markers(family)
        self._assistant_start_ids = self.template.tokenizer.encode(header, add_special_tokens=False)
        self._message_end_ids = self.template.tokenizer.encode(end, add_special_tokens=False)
        self._empty_thinking = []
        cls = type(self.processor).__name__
        if expected_processor_class and cls != expected_processor_class:
            raise ValueError(f"Expected {expected_processor_class}, loaded {cls}")
        self.runtime_info = dict(
            model_path=str(Path(model_path).resolve()),
            model_type=family,
            processor_class=cls,
            device=str(device),
            dtype=dtype,
            hookpoint=hookpoint,
            max_length=max_length,
            attn_implementation="eager",
        )

    def _prepare_batch(self, conversation, *, enforce_length=True):
        batch = encode(
            self.template, self.model.config.model_type, conversation.messages, conversation.images
        )
        length = batch["input_ids"].shape[-1]
        if enforce_length and length > self.max_length:
            raise SequenceTooLongError(conversation.sample_id, length, self.max_length)
        return {
            k: v.to(
                device=self.device,
                dtype=getattr(torch, self.dtype_name) if k == "pixel_values" else v.dtype,
            )
            for k, v in batch.items()
        }
