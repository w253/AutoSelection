from PIL import Image

from .vlm_runtime import QwenMetricModel, SequenceTooLongError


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


class InternVLMetricModel(QwenMetricModel):

    def __init__(
        self,
        *,
        model_path,
        device,
        dtype,
        max_length,
        max_dynamic_patch,
        expected_processor_class=None,
        hookpoint=None,
        **options,
    ):
        import torch
        from transformers import AutoModel, AutoTokenizer

        if str(device).startswith("npu"):
            __import__("torch_npu")
            torch.npu.set_device(device)
        self.torch, self.device = (torch, torch.device(device))
        self.dtype_name, self.max_length = (dtype, max_length)
        self.max_dynamic_patch = int(max_dynamic_patch)
        if self.max_dynamic_patch < 1:
            raise ValueError("max_dynamic_patch must be positive")
        self.processor = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True, use_fast=False
        )
        if expected_processor_class and type(self.processor).__name__ != expected_processor_class:
            raise ValueError("InternVL tokenizer differs from the SAE training tokenizer")
        self.model = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            dtype=getattr(torch, dtype),
            low_cpu_mem_usage=True,
            use_flash_attn=False,
        )
        self.model.requires_grad_(False).eval().to(self.device)
        self.image_token_id = self.processor.convert_tokens_to_ids("<IMG_CONTEXT>")
        if self.image_token_id in (None, self.processor.unk_token_id):
            raise ValueError("InternVL tokenizer lacks <IMG_CONTEXT>")
        self.model.img_context_token_id = self.image_token_id
        self.hookpoint = hookpoint
        self.layer = self.model.get_submodule(hookpoint) if hookpoint else None
        self.runtime_info = dict(
            model_type="internvl_chat",
            model_path=str(model_path),
            hookpoint=hookpoint,
            max_dynamic_patch=self.max_dynamic_patch,
            dtype=dtype,
            device=str(device),
            processor_class=type(self.processor).__name__,
            processor_use_fast=False,
        )

    def _forward(self, batch):
        model = self.model if "pixel_values" in batch else self.model.language_model
        return model(**batch, use_cache=False, return_dict=True)

    def _prepare_batch(
        self,
        conversation,
        *,
        capture_users=False,
        allow_visual_only_prefix=False,
        strict_visual_prefix=False,
    ):
        import numpy as np

        torch = self.torch
        cfg = self.model.config
        size = int(cfg.force_image_size or cfg.vision_config.image_size)
        tiles, image_tokens = ([], [])
        for path in conversation.images:
            with Image.open(path) as image:
                parts = _internvl_tiles(
                    image.convert("RGB"), size, self.max_dynamic_patch, cfg.use_thumbnail
                )
            tiles.extend(parts)
            image_tokens.append(
                "<img>" + "<IMG_CONTEXT>" * (self.model.num_image_token * len(parts)) + "</img>"
            )
        template = self.model.conv_template.copy()
        template.system_message = self.model.system_message
        tags = []
        images = iter(image_tokens)
        for turn in conversation.messages:
            role, content = (turn["role"], turn["content"])
            if role == "system":
                template.system_message = content
                continue
            parts = content.split("<image>")
            text = parts[0] + "".join((next(images) + part for part in parts[1:]))
            if role == "assistant" or capture_users:
                tag = f"__AUTOSELECTION_VL_{role.upper()}_{len(tags)}__"
                tags.append((tag, text, role))
                text = tag
            template.append_message(template.roles[int(role == "assistant")], text)
        prompt = template.get_prompt()
        spans = []
        offset = 0
        for tag, answer, role in tags:
            if prompt.count(tag) != 1:
                raise ValueError("Ambiguous assistant boundary in InternVL template")
            start = prompt.index(tag, offset)
            prompt = prompt[:start] + answer + prompt[start + len(tag) :]
            offset = start + len(answer)
            spans.append((start, offset, role))
        batch = dict(self.processor(prompt, return_tensors="pt", truncation=False))
        ids = batch["input_ids"][0].tolist()
        if ids.count(self.image_token_id) != len(tiles) * self.model.num_image_token:
            raise ValueError(
                f"{conversation.sample_id}: InternVL image tokens differ from tile count"
            )
        if allow_visual_only_prefix and (not spans) and tiles:
            context = cfg.llm_config.max_position_embeddings
            threshold = min(self.max_length, context)
            if strict_visual_prefix:
                context = threshold
            if len(ids) > threshold:
                visual_end = len(ids) - ids[::-1].index(self.image_token_id)
                if visual_end > context:
                    raise SequenceTooLongError(conversation.sample_id, visual_end, context)
                keep = max(threshold, visual_end)
                print(
                    f"PRISM {conversation.sample_id}: input={len(ids)} last_image_end={visual_end} forward={keep} context={context}",
                    flush=True,
                )
                batch = {key: tensor[:, :keep] for key, tensor in batch.items()}
        elif len(ids) > self.max_length:
            raise SequenceTooLongError(conversation.sample_id, len(ids), self.max_length)
        self.answer_ranges = []
        self.user_ranges = []
        for start, end, role in spans:
            prefix = self.processor.encode(prompt[:start], add_special_tokens=True)
            through = self.processor.encode(prompt[:end], add_special_tokens=True)
            if (
                ids[: len(prefix)] != prefix
                or ids[: len(through)] != through
                or len(prefix) >= len(through)
            ):
                raise ValueError("InternVL answer boundary is not token aligned")
            ranges = self.answer_ranges if role == "assistant" else self.user_ranges
            ranges.append((len(prefix), len(through)))
        if tiles:
            pixels = (
                torch.stack(
                    [
                        torch.from_numpy(np.asarray(t, dtype=np.float32).copy()).permute(2, 0, 1)
                        for t in tiles
                    ]
                )
                / 255
            )
            mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
            std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
            batch["pixel_values"] = ((pixels - mean) / std).to(getattr(torch, self.dtype_name))
            batch["image_flags"] = torch.ones((len(tiles), 1), dtype=torch.long)
        return {k: v.to(self.device) for k, v in batch.items()}

    def _assistant_mask(self, input_ids, *, expected_segments):
        if len(self.answer_ranges) != expected_segments:
            raise ValueError("InternVL assistant segment count changed")
        mask = self.torch.zeros_like(input_ids, dtype=self.torch.bool)
        for start, end in self.answer_ranges:
            mask[0, start:end] = True
        return mask
