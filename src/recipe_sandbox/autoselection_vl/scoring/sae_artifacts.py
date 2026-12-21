from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict


@dataclass(frozen=True)
class SaeArtifactContract:
    directory: Path
    metadata: Dict[str, Any]
    configuration: Dict[str, Any]
    tensor_path: Path


def _json_object(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise ValueError("Invalid metadata: {}".format(path))
    return payload


def load_sae_artifact_contract(path: str | Path) -> SaeArtifactContract:
    directory = Path(path).resolve()
    if not directory.is_dir():
        raise FileNotFoundError("Missing encoder directory: {}".format(directory))
    artifact_path = directory / "artifact.json"
    config_path = directory / "cfg.json"
    tensor_path = directory / "sae.safetensors"
    for required in (artifact_path, config_path, tensor_path):
        if not required.is_file():
            raise FileNotFoundError("Missing encoder file: {}".format(required))
    if tensor_path.stat().st_size <= 0:
        raise ValueError("Empty weights: {}".format(tensor_path))
    metadata = _json_object(artifact_path)
    configuration = _json_object(config_path)
    expected_values = {
        "artifact_type": "encoder_only",
        "dtype": "float32",
        "pooling": "mean_nonpadding",
    }
    for key, expected in expected_values.items():
        if metadata.get(key) != expected:
            raise ValueError("Expected {} to be {}".format(key, expected))
    if (
        not isinstance(metadata.get("hookpoint"), str)
        or not metadata["hookpoint"].strip()
        or metadata["hookpoint"] != metadata["hookpoint"].strip()
    ):
        raise ValueError("Missing hookpoint")
    if not isinstance(metadata.get("input_policy"), dict) or not metadata["input_policy"]:
        raise ValueError("Missing input policy")
    d_in = metadata.get("d_in")
    if isinstance(d_in, bool) or not isinstance(d_in, int) or d_in <= 0:
        raise ValueError("Invalid input dimension")
    config_d_in = configuration.get("d_in")
    if (
        isinstance(config_d_in, bool)
        or not isinstance(config_d_in, int)
        or config_d_in <= 0
        or (config_d_in != d_in)
    ):
        raise ValueError("Inconsistent encoder dimensions")
    return SaeArtifactContract(
        directory=directory, metadata=metadata, configuration=configuration, tensor_path=tensor_path
    )
