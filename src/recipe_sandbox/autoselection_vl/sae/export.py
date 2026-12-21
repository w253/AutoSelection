from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def model_identity(path: Path) -> dict:
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    files = sorted(list(path.glob("*.safetensors")) + list(path.glob("pytorch_model*.bin")))
    if not files:
        raise ValueError(f"no local model weights found: {path}")
    auxiliary = sorted(
        {
            file
            for pattern in ["*.json", "*.py", "*.txt", "*.model", "*.jinja"]
            for file in path.glob(pattern)
        }
    )
    return {
        "config": config,
        "weights": [
            {"name": file.name, "size": file.stat().st_size, "mtime_ns": file.stat().st_mtime_ns}
            for file in files
        ],
        "auxiliary_files": [
            {"name": file.name, "size": file.stat().st_size, "mtime_ns": file.stat().st_mtime_ns}
            for file in auxiliary
        ],
    }


def export_encoder(source: Path, destination: Path, metadata: dict) -> None:
    """Publish only the inference tensors and their input contract."""
    if destination.exists():
        raise FileExistsError(destination)
    keys = {"encoder.weight", "encoder.bias", "b_dec"}
    with safe_open(str(source / "sae.safetensors"), framework="pt", device="cpu") as handle:
        tensors = {key: handle.get_tensor(key).contiguous() for key in keys}
    if any((value.dtype != torch.float32 for value in tensors.values())):
        raise ValueError("public SAE precision alignment requires FP32 export")
    config = json.loads((source / "cfg.json").read_text(encoding="utf-8"))
    d_in = config["d_in"]
    width = config.get("num_latents", 0) or d_in * config["expansion_factor"]
    if (
        tensors["encoder.weight"].shape != (width, d_in)
        or tensors["encoder.bias"].shape != (width,)
        or tensors["b_dec"].shape != (d_in,)
        or any((not torch.isfinite(value).all() for value in tensors.values()))
    ):
        raise ValueError("invalid encoder tensor shapes or nonfinite weights")
    info = dict(
        metadata,
        artifact_type="encoder_only",
        dtype="float32",
        pooling="mean_nonpadding",
        parameters=sum((value.numel() for value in tensors.values())),
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sae-export-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "encoder"
        staging.mkdir()
        save_file(tensors, str(staging / "sae.safetensors"))
        (staging / "cfg.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        (staging / "artifact.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        staging.rename(destination)
