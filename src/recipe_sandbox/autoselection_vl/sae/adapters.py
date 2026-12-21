from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import image_path, messages


class SampleRejected(ValueError):
    pass


class _StopForward(Exception):
    pass


def _internvl_tiles(
    image: Image.Image, image_size: int, maximum: int, thumbnail: bool
) -> list[Image.Image]:
    width, height = image.size
    ratio = width / height
    grids = sorted(
        {(x, y) for x in range(1, maximum + 1) for y in range(1, maximum + 1) if x * y <= maximum},
        key=lambda item: item[0] * item[1],
    )
    chosen = (1, 1)
    difference = float("inf")
    for grid in grids:
        distance = abs(ratio - grid[0] / grid[1])
        if distance < difference or (
            distance == difference and width * height > 0.5 * image_size**2 * grid[0] * grid[1]
        ):
            chosen, difference = (grid, distance)
    resized = image.resize(
        (chosen[0] * image_size, chosen[1] * image_size), Image.Resampling.BICUBIC
    )
    tiles = [
        resized.crop((x * image_size, y * image_size, (x + 1) * image_size, (y + 1) * image_size))
        for y in range(chosen[1])
        for x in range(chosen[0])
    ]
    if thumbnail and len(tiles) > 1:
        tiles.append(image.resize((image_size, image_size), Image.Resampling.BICUBIC))
    return tiles


class VlmAdapter:

    def __init__(self, task: dict, config: dict, device: torch.device):
        from transformers import AutoModel, AutoProcessor, AutoTokenizer

        from ..scoring.qwen_models import conditional_generation_class, use_tokenizer_template

        self.task, self.config, self.device = (task, config, device)
        self.family = task["adapter"]
        path = task["model_path"]
        if self.family in ("qwen2_5_vl", "qwen3_5", "llava"):
            if self.family == "llava":
                from ..scoring.llava_phi import load_processor

                self.processor = load_processor(path, use_fast=True)
            else:
                self.processor = AutoProcessor.from_pretrained(
                    path, max_pixels=int(config["max_pixels"]), use_fast=True
                )
            if self.family == "qwen3_5":
                use_tokenizer_template(self.processor)
            self.model = conditional_generation_class(self.family).from_pretrained(
                path,
                dtype=torch.bfloat16,
                attn_implementation=config["attn_implementation"],
                low_cpu_mem_usage=True,
            )
            candidates = ["model.language_model.layers", "model.layers"]
            self.visual_token_id = int(self.model.config.image_token_id)
            language_config = getattr(self.model.config, "text_config", self.model.config)
        elif self.family in ("gemma3", "phi3_v"):
            from ..scoring.swift_vlm import load_runtime

            self.model, self.processor, self.template = load_runtime(
                path, self.family, torch.bfloat16, device
            )
            candidates = (
                ["model.layers"] if self.family == "phi3_v" else ["model.language_model.layers"]
            )
            language_config = getattr(self.model.config, "text_config", self.model.config)
            self.visual_token_id = (
                -1 if self.family == "phi3_v" else self.model.config.image_token_id
            )
        elif self.family == "internvl2_5":
            self.processor = AutoTokenizer.from_pretrained(
                path, trust_remote_code=True, use_fast=False
            )
            if isinstance(self.processor, bool):
                raise ValueError("InternVL tokenizer failed to load; check sentencepiece==0.2.0")
            self.model = AutoModel.from_pretrained(
                path,
                trust_remote_code=True,
                dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                use_flash_attn=False,
            )
            candidates = ["language_model.model.layers"]
            self.visual_token_id = self.processor.convert_tokens_to_ids("<IMG_CONTEXT>")
            if self.visual_token_id is None or self.visual_token_id == self.processor.unk_token_id:
                raise ValueError("InternVL tokenizer lacks <IMG_CONTEXT>")
            self.model.img_context_token_id = self.visual_token_id
            language_config = self.model.config.llm_config
        else:
            raise ValueError("unsupported VLM adapter")
        self.model.requires_grad_(False).eval().to(device)
        self.model.config.use_cache = False
        self.d_in = int(language_config.hidden_size)
        for candidate in candidates:
            try:
                layers = self.model.get_submodule(candidate)
            except AttributeError:
                continue
            break
        else:
            raise ValueError("cannot locate decoder layers; inspect the local model implementation")
        index = task["layer_index"]
        if not isinstance(index, int) or isinstance(index, bool):
            raise ValueError("layer_index must be an integer")
        index = index if index >= 0 else len(layers) + index
        if not 0 <= index < len(layers):
            raise ValueError("decoder layer index out of range")
        self.hookpoint = f"{candidate}.{index}"
        self.layer = layers[index]

    def prepare(self, record: dict) -> dict:
        root = Path(self.config["image_root"])
        try:
            with Image.open(image_path(root, record["image"])) as source:
                image = source.convert("RGB")
        except OSError as error:
            raise SampleRejected(f"image decode failed: {error}") from error
        turns = messages(record, bool(self.config["include_answers"]))
        if self.family == "llava":
            from ..scoring.llava_phi import render

            prompt = render(
                ((turn["role"], turn["text"]) for turn in turns), self.processor.tokenizer.bos_token
            )
            batch = self.processor(
                text=[prompt], images=[image], return_tensors="pt", add_special_tokens=False
            )
        elif self.family in ("gemma3", "phi3_v"):
            from ..scoring.swift_vlm import encode

            batch = encode(
                self.template,
                self.family,
                [{"role": t["role"], "content": t["text"]} for t in turns],
                [image],
            )
        elif self.family == "internvl2_5":
            batch = self._prepare_internvl(image, turns)
        else:
            batch = self._prepare_qwen(image, turns)
        if batch["input_ids"].shape[1] > int(self.config["max_length"]):
            raise SampleRejected(
                f"sequence length {batch['input_ids'].shape[1]} exceeds max_length"
            )
        return {
            key: value.to(
                device=self.device, dtype=torch.bfloat16 if key == "pixel_values" else value.dtype
            )
            for key, value in batch.items()
        }

    def _prepare_qwen(self, image: Image.Image, turns: list[dict]) -> dict:
        dialog = []
        for turn in turns:
            content = []
            for index, part in enumerate(turn["text"].split("<image>")):
                if index:
                    content.append({"type": "image"})
                if part:
                    content.append({"type": "text", "text": part})
            dialog.append({"role": turn["role"], "content": content})
        text = self.processor.apply_chat_template(
            dialog, tokenize=False, add_generation_prompt=False
        )
        return dict(self.processor(text=[text], images=[image], return_tensors="pt", padding=False))

    def _prepare_internvl(self, image: Image.Image, turns: list[dict]) -> dict:
        size = int(self.model.config.force_image_size or self.model.config.vision_config.image_size)
        tiles = _internvl_tiles(
            image,
            size,
            int(self.config["max_dynamic_patch"]),
            bool(self.model.config.use_thumbnail),
        )
        pixels = torch.stack(
            [
                torch.from_numpy(np.asarray(tile, dtype=np.float32).copy()).permute(2, 0, 1) / 255
                for tile in tiles
            ]
        )
        mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        conversation = self.model.conv_template.copy()
        conversation.system_message = self.model.system_message
        image_tokens = (
            "<img>" + "<IMG_CONTEXT>" * (int(self.model.num_image_token) * len(tiles)) + "</img>"
        )
        for turn in turns:
            role = conversation.roles[0 if turn["role"] == "user" else 1]
            conversation.append_message(role, turn["text"].replace("<image>", image_tokens))
        tokens = self.processor(conversation.get_prompt(), return_tensors="pt", truncation=False)
        batch = dict(
            tokens,
            pixel_values=(pixels - mean) / std,
            image_flags=torch.ones((len(tiles), 1), dtype=torch.long),
        )
        if int((batch["input_ids"] == self.visual_token_id).sum()) != len(tiles) * int(
            self.model.num_image_token
        ):
            raise ValueError("InternVL image token count differs from image features")
        return batch

    def extract(self, record: dict) -> tuple[torch.Tensor, dict]:
        batch = self.prepare(record)
        value = None

        def capture(module, inputs, output):
            nonlocal value
            value = (output[0] if isinstance(output, (tuple, list)) else output).detach()
            raise _StopForward()

        handle = self.layer.register_forward_hook(capture)
        try:
            with torch.no_grad():
                try:
                    self.model(**batch, use_cache=False)
                except _StopForward:
                    pass
        finally:
            handle.remove()
        mask = batch["attention_mask"][0].bool()
        if (
            value is None
            or value.ndim != 3
            or value.shape[:2] != batch["input_ids"].shape
            or (value.shape[-1] != self.d_in)
        ):
            raise ValueError("captured activations do not match token positions/hidden width")
        activations = value[0][mask].float().cpu()
        if not len(activations) or not torch.isfinite(activations).all():
            raise ValueError("empty or nonfinite frozen model activations")
        visual = int(((batch["input_ids"][0] == self.visual_token_id) & mask).sum())
        if not visual:
            raise ValueError("image input produced no valid visual tokens")
        report = {
            "id": record["id"],
            "tokens": len(activations),
            "visual_tokens": visual,
            "text_tokens": len(activations) - visual,
            "hookpoint": self.hookpoint,
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
        return (activations, report)
