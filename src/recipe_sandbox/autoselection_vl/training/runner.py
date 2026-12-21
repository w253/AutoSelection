from __future__ import annotations

import importlib.metadata
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict

import yaml

from ..config import REPOSITORY_ROOT, repository_path, require
from .config import TRAINING_STAGES
from .data import read_training_jsonl
from .process_runtime import run_managed_process

PROJECT_ONLY_KEYS = {
    "model_path",
    "train_type",
    "reward_function",
    "record_sample_feedback",
    "record_reward_feedback",
    "max_dynamic_patch",
    "loss_chunk_size",
}


def runtime_environment(runtime):
    environment = dict(os.environ)
    device_type = runtime["device_type"]
    devices = runtime["devices"]
    if device_type not in {"npu", "cuda", "cpu"} or not isinstance(devices, list) or (not devices):
        raise ValueError("Expected a runtime device list")
    if len(set(devices)) != len(devices):
        raise ValueError("Duplicate devices")
    if device_type in {"npu", "cuda"}:
        key = "ASCEND_RT_VISIBLE_DEVICES" if device_type == "npu" else "CUDA_VISIBLE_DEVICES"
        environment[key] = ",".join((str(device) for device in devices))
    environment["NPROC_PER_NODE"] = str(len(devices))
    environment["PYTHONPATH"] = (
        str(REPOSITORY_ROOT / "src") + os.pathsep + environment.get("PYTHONPATH", "")
    )
    return environment


def train(stage, config, runtime, dataset_path, output_dir, log_path):
    """Run a new training job and locate the model it produced."""
    values = dict(config)

    environment = runtime_environment(runtime)
    batch = (
        int(values["per_device_train_batch_size"])
        * int(values["gradient_accumulation_steps"])
        * len(runtime["devices"])
    )
    if stage == "grpo" and batch % int(values["num_generations"]):
        raise ValueError("Generation count must divide the global batch")
    if stage == "grpo" and values.get("use_vllm") and (values.get("vllm_mode") == "colocate"):
        if runtime["device_type"] == "npu" and (
            values.get("full_determinism") or environment.get("ASCEND_LAUNCH_BLOCKING") == "1"
        ):
            values["vllm_enforce_eager"] = True
        tp = int(values["vllm_tensor_parallel_size"])
        if tp < 1 or len(runtime["devices"]) % tp:
            raise ValueError("Rollout parallelism must divide the device count")
    if stage == "grpo" and runtime["device_type"] == "npu":
        environment["VLLM_ASCEND_ENABLE_NZ"] = "0"
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)

    values.update(
        output_dir=str(output),
        save_strategy="epoch",
        save_total_limit=1,
        save_only_model=True,
        add_version=False,
    )
    if stage == "grpo":
        environment["AUTOSELECTION_VL_REWARD_FUNCTION"] = values["reward_function"]
    if values.get("record_sample_feedback"):
        environment["AUTOSELECTION_VL_LOSS_CHUNK_SIZE"] = str(values["loss_chunk_size"])
    text = read_training_jsonl(Path(dataset_path), stage, text_only=values.get("text_only", False))
    environment.pop("AUTOSELECTION_VL_REWARD_FEEDBACK_DIR", None)
    if values.get("record_reward_feedback"):
        environment["AUTOSELECTION_VL_REWARD_FEEDBACK_DIR"] = str(output / "reward_feedback")
    if values.get("record_sample_feedback") or stage == "grpo":
        import json

        rows = [json.loads(line) for line in text.split("\n") if line]
        text = "".join(
            (json.dumps({**row, "channel": row["id"]}, ensure_ascii=False) + "\n" for row in rows)
        )
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".jsonl",
            prefix=".swift-input-",
            dir=Path(dataset_path).parent,
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(text)
        arguments = _swift_arguments(stage, values, temporary)
        _run_swift("sft" if stage == "sft" else "rlhf", arguments, environment, log_path=log_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    checkpoints = sorted(
        (p for p in output.glob("checkpoint-*") if p.is_dir() and p.name[11:].isdigit()),
        key=lambda p: int(p.name[11:]),
    )
    checkpoint = checkpoints[-1] if checkpoints else output
    if not (checkpoint / "config.json").is_file() or not (
        list(checkpoint.glob("*.safetensors")) or list(checkpoint.glob("pytorch_model*.bin"))
    ):
        raise FileNotFoundError(f"Incomplete model: {checkpoint}")
    return checkpoint


def _ms_swift_major_version() -> int:
    try:
        version = importlib.metadata.version("ms-swift")
    except importlib.metadata.PackageNotFoundError as error:
        raise RuntimeError("Missing ms-swift") from error
    try:
        return int(version.split(".", 1)[0])
    except ValueError as error:
        raise RuntimeError("Invalid ms-swift version: {}".format(version)) from error


def _swift_arguments(stage: str, config: Dict[str, Any], dataset_path: Path) -> Dict[str, Any]:
    if stage not in TRAINING_STAGES:
        raise ValueError("Unknown stage: " + stage)

    arguments = {key: value for key, value in config.items() if key not in PROJECT_ONLY_KEYS}
    null_keys = sorted((key for key, value in arguments.items() if value is None))
    if null_keys:
        raise ValueError("{} missing settings: {}".format(stage.upper(), ", ".join(null_keys)))
    model_path = repository_path(
        require(config, "model_path", "{} configuration".format(stage.upper()))
    )
    arguments["model"] = str(model_path)
    arguments["dataset"] = str(dataset_path)
    train_type = str(require(config, "train_type", "{} configuration".format(stage.upper())))

    if _ms_swift_major_version() >= 4:
        arguments["tuner_type"] = train_type
    else:
        arguments["train_type"] = train_type
    arguments["output_dir"] = str(repository_path(require(arguments, "output_dir", "training")))
    if stage == "grpo":
        arguments["rlhf_type"] = "grpo"

        arguments["reward_funcs"] = ["autoselection_vl_user_reward"]
        arguments["external_plugins"] = [str(Path(__file__).with_name("reward_plugin.py"))]
    if arguments.get("model_type") == "llava1_5_hf":
        arguments.setdefault("external_plugins", []).append(
            str(Path(__file__).with_name("llava_phi_plugin.py"))
        )
    if stage == "grpo" or config.get("record_sample_feedback"):
        arguments["remove_unused_columns"] = False
        arguments["split_dataset_ratio"] = 0.0
    if config.get("record_sample_feedback"):
        arguments["external_plugins"] = list(arguments.get("external_plugins", [])) + [
            str(Path(__file__).with_name("sample_feedback.py"))
        ]
        arguments["callbacks"] = list(arguments.get("callbacks", [])) + [
            "autoselection_vl_sample_feedback"
        ]
        arguments["use_logits_to_keep"] = False
    if (
        stage == "sft"
        and arguments.get("model_type") == "gemma3_vision"
        and (arguments.get("deepspeed") == "zero3")
    ):
        arguments["external_plugins"] = [
            *arguments.get("external_plugins", []),
            str(Path(__file__).with_name("gemma3_zero3_plugin.py")),
        ]
    progress_plugin = str(Path(__file__).with_name("progress_callback.py"))
    arguments["external_plugins"] = list(
        dict.fromkeys([*arguments.get("external_plugins", []), progress_plugin])
    )
    arguments["callbacks"] = list(
        dict.fromkeys([*arguments.get("callbacks", []), "autoselection_vl_progress"])
    )
    return arguments


def _run_swift(
    command_name: str,
    arguments: Dict[str, Any],
    environment: Dict[str, str],
    *,
    log_path: str | Path | None = None,
) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", encoding="utf-8", delete=False
        ) as temporary_file:
            yaml.safe_dump(arguments, temporary_file, allow_unicode=True, sort_keys=False)
            temporary_path = Path(temporary_file.name)
        budget = {
            key: arguments.get(key)
            for key in (
                "tuner_type",
                "train_type",
                "num_train_epochs",
                "max_steps",
                "learning_rate",
                "warmup_ratio",
                "warmup_steps",
                "per_device_train_batch_size",
                "gradient_accumulation_steps",
                "deepspeed",
                "gradient_checkpointing",
            )
        }
        budget_text = "[Training settings] " + str(budget)
        print(budget_text, flush=True)

        command = ["swift", command_name, "--config", str(temporary_path)]
        from ..progress import relay_training_progress

        if log_path is None:
            run_managed_process(command, cwd=REPOSITORY_ROOT, env=environment)
        else:
            destination = Path(log_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("x", encoding="utf-8") as log_stream:
                log_stream.write(budget_text + "\n")
                log_stream.flush()
                with relay_training_progress(destination):
                    run_managed_process(
                        command,
                        cwd=REPOSITORY_ROOT,
                        env=environment,
                        stdout=log_stream,
                        stderr=subprocess.STDOUT,
                        text=True,
                    )
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
