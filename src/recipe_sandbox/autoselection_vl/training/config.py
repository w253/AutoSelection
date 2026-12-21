import json
from pathlib import Path

from ..benchmarks.spec import resolve_callable
from ..config import checked, fields, load_yaml, positive, repository_path, template

TRAINING_STAGES = {"sft", "grpo"}


def model_options(metadata):
    """Resolve the backend protocol without choosing a checkpoint."""
    kind = metadata["model_type"]
    if kind == "llava":
        from ..scoring.llava_phi import SWIFT_MODEL_TYPE, SWIFT_TEMPLATE

        return {"model_type": SWIFT_MODEL_TYPE, "template": SWIFT_TEMPLATE}
    if kind in {"gemma3", "phi3_v"}:
        name = {"gemma3": "gemma3_vision", "phi3_v": "phi3_vision"}[kind]
        return {"model_type": name, "template": name}
    if kind == "internvl_chat":
        return {"model_type": "internvl2_5"}
    if kind in {"qwen2_5_vl", "qwen2_5_vl_text", "qwen3_5"}:
        return {}
    raise ValueError(f"Unsupported model type {kind}")


def load_training_config(stage, path):
    if stage not in TRAINING_STAGES:
        raise ValueError("Unsupported training stage")
    data = checked(load_yaml(path), template(stage))
    fields(
        data,
        "model_path train_type num_train_epochs learning_rate max_length max_pixels attn_impl torch_dtype per_device_train_batch_size gradient_accumulation_steps",
    )
    positive(data, "max_length max_pixels per_device_train_batch_size gradient_accumulation_steps")
    if (
        not isinstance(data["learning_rate"], (float, int))
        or data["learning_rate"] <= 0
        or data["num_train_epochs"] <= 0
    ):
        raise ValueError("Invalid training budget")
    if data["train_type"] != "full":
        raise ValueError("Expected full training to produce a directly evaluable model")
    if stage == "grpo":
        if data.get("use_vllm"):
            fields(data, "vllm_mode")
            if data["vllm_mode"] == "colocate":
                positive(data, "vllm_tensor_parallel_size")
        fields(data, "reward_function max_completion_length num_generations")
        positive(data, "max_completion_length num_generations")
        resolve_callable(data["reward_function"])
    data["model_path"] = str(repository_path(data["model_path"]))
    metadata = json.loads((Path(data["model_path"]) / "config.json").read_text(encoding="utf8"))
    if metadata["model_type"] == "internvl_chat":
        positive(data, "max_dynamic_patch")
    data.update(model_options(metadata))
    return {k: v for k, v in data.items() if v is not None and v != []}
