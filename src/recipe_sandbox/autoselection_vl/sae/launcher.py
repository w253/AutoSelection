import json
import re
import subprocess
import sys
from pathlib import Path

from ..config import (
    checked,
    fields,
    load_yaml,
    new_output,
    positive,
    repository_path,
    selection,
    template,
)
from .runtime import build_runtime_environment

FAMILIES = {"qwen2_5_vl", "qwen3_5", "llava", "phi3_v", "gemma3", "internvl2_5"}


def validate_config(config):
    config = checked(config, template("sae"))
    fields(
        config,
        "source_json image_root output_root model_output_root validation_size seed include_answers sae.k sae.expansion_factor attn_implementation max_pixels max_length max_dynamic_patch token_batch_size buffer_tokens learning_rate warmup_ratio max_grad_norm eval_every tasks runtime.devices runtime.device_type",
    )
    selection(config, "all_records", "train_sample_size")
    positive(
        config,
        "validation_size max_pixels max_length max_dynamic_patch token_batch_size buffer_tokens eval_every",
    )
    positive(config["sae"], "k expansion_factor")
    if (config["max_epochs"] is None) == (config["max_steps"] is None):
        raise ValueError("Choose one SAE budget")
    positive(config, "max_steps" if config["max_epochs"] is None else "max_epochs")
    if (
        config["learning_rate"] <= 0
        or config["max_grad_norm"] <= 0
        or not 0 <= config["warmup_ratio"] <= 1
        or config["buffer_tokens"] < config["token_batch_size"]
    ):
        raise ValueError("Invalid optimizer or buffer settings")
    build_runtime_environment(config["runtime"])
    for key in ["source_json", "image_root", "output_root", "model_output_root"]:
        config[key] = str(repository_path(config[key]))
    if not Path(config["source_json"]).is_file() or not Path(config["image_root"]).is_dir():
        raise ValueError("Invalid SAE input paths")
    names = set()
    for task in config["tasks"]:
        if (
            set(task) != {"name", "adapter", "model_path", "layer_index"}
            or not re.fullmatch("[a-zA-Z0-9_-]+", task["name"])
            or task["name"].casefold() in names
        ):
            raise ValueError("Invalid or repeated SAE task")
        names.add(task["name"].casefold())
        if task["adapter"] not in FAMILIES or type(task["layer_index"]) is not int:
            raise ValueError("Invalid adapter or layer")
        task["model_path"] = str(repository_path(task["model_path"]))
        if not Path(task["model_path"]).is_dir():
            raise FileNotFoundError(task["model_path"])
    return config


def run_training(config_path):
    from .data import prepare_dataset

    config = validate_config(load_yaml(config_path))
    run_root = new_output(config["output_root"])
    export = new_output(config["model_output_root"])
    data_root = run_root / "data"
    prepare_dataset(
        Path(config["source_json"]),
        Path(config["image_root"]),
        data_root,
        config["seed"],
        config["validation_size"],
        config["train_sample_size"],
        config["include_answers"],
    )
    resolved = run_root / "config.json"
    resolved.write_text(json.dumps(config), encoding="utf8")
    environment = build_runtime_environment(config["runtime"])
    devices = config["runtime"]["devices"]
    environment.update(
        AUTOSELECTION_VL_SAE_CONFIG=str(resolved), AUTOSELECTION_VL_SAE_DATA=str(data_root)
    )
    for task in config["tasks"]:
        task_root = run_root / ("task-" + task["name"])
        task_root.mkdir()
        environment.update(
            AUTOSELECTION_VL_SAE_TASK=task["name"],
            AUTOSELECTION_VL_SAE_OUTPUT=str(task_root),
            AUTOSELECTION_VL_SAE_EXPORT=str(export / task["name"]),
        )
        command = [
            sys.executable,
            "-u",
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={len(devices)}",
            "-m",
            "recipe_sandbox.autoselection_vl.sae.train",
        ]
        subprocess.run(command, env=environment, check=True)
