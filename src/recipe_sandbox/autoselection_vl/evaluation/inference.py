from __future__ import annotations

import errno
import json
import secrets
import socket
import sys
from pathlib import Path

from ..config import REPOSITORY_ROOT
from ..progress import Progress
from ..training.process_runtime import managed_process
from ..training.runner import runtime_environment
from .scorers import _response_text


def available_hccl_block(excluded):
    from contextlib import ExitStack

    blocks = list(range(16384, 32768, 32))
    secrets.SystemRandom().shuffle(blocks)
    for base in blocks:
        if base in excluded:
            continue
        with ExitStack() as probes:
            try:
                for port in range(base, base + 32):
                    sock = probes.enter_context(socket.socket())
                    sock.bind(("", port))
            except OSError as error:
                if error.errno == errno.EADDRINUSE:
                    continue
                raise
        return base
    raise RuntimeError("No available HCCL host port block for evaluation")


def infer(checkpoint, requests, config, runtime, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    log = directory / "inference.log"

    from ..training.config import model_options

    metadata = json.loads((Path(checkpoint) / "config.json").read_text(encoding="utf8"))
    options = model_options(metadata)
    if "template" in options:
        options["template_type"] = options.pop("template")
    if metadata["model_type"] == "llava":
        options["engine_kwargs"] = {
            "mm_processor_kwargs": dict(
                patch_size=metadata["vision_config"]["patch_size"],
                vision_feature_select_strategy=metadata["vision_feature_select_strategy"],
                num_additional_image_tokens=1,
            )
        }
    config = {**config, "engine": {**config["engine"], **options}}
    result, failure = _infer_once(checkpoint, requests, config, runtime, directory)
    if failure is not None:
        raise RuntimeError(f"Failed evaluation shard {failure}, see {log}")
    return result


def _infer_once(checkpoint, requests, config, runtime, directory):
    import time
    from contextlib import ExitStack

    from ..scoring.llava_phi import SWIFT_TEMPLATE
    from .parallel import device_groups, merge_predictions, split_requests

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model = json.loads((Path(checkpoint) / "config.json").read_text(encoding="utf-8"))
    template_type = config["engine"].get("template_type")
    eager_transformers = (
        config.get("backend") == "transformers_eager"
        or template_type in ("gemma3_vision", "phi3_vision")
        or (runtime["device_type"] == "npu" and template_type == SWIFT_TEMPLATE)
    )
    if eager_transformers:
        groups = [[device] for device in runtime["devices"]]
    else:
        groups = device_groups(config["engine"]["tensor_parallel_size"], runtime["devices"], model)
    plans = split_requests(requests, groups)
    output_path = directory / "predictions.json"

    payload = dict(
        checkpoint=str(checkpoint), requests=requests, config=config, output=str(output_path)
    )
    (directory / "inference.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )
    (directory / "shard_plan.json").write_text(
        json.dumps(
            [
                dict(devices=g, tp=len(g), ids=[(r["benchmark"], r["id"]) for r in rows])
                for g, rows in plans
            ],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    outputs = []
    progress = Progress(f"Evaluation/{directory.name}", len(requests), unit="questions")
    progress.update(0, "Loading model")
    failure = None
    with ExitStack() as stack:
        stream = stack.enter_context((directory / "inference.log").open("a", encoding="utf-8"))
        pending = []
        counters = []
        hccl_blocks = set()
        for index, (devices, assigned) in enumerate(plans):
            shard = directory / f"shard-{index}"
            shard.mkdir(exist_ok=True)
            output = shard / "predictions.json"
            if output.exists():
                raise FileExistsError(output)
            progress_path = shard / "progress.txt"
            progress_path.write_text("", encoding="utf-8")
            counters.append([stack.enter_context(progress_path.open(encoding="utf-8")), 0])
            outputs.append(output)
            effective = {
                **config,
                "engine": {**config["engine"], "tensor_parallel_size": len(devices)},
            }
            if eager_transformers:
                effective["backend"] = "transformers_eager"
                effective["device_type"] = runtime["device_type"]
            path = shard / "inference.json"
            path.write_text(
                json.dumps(
                    dict(
                        checkpoint=str(checkpoint),
                        requests=assigned,
                        config=effective,
                        output=str(output),
                        progress=str(progress_path),
                    ),
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            environment = runtime_environment({**runtime, "devices": devices})
            if runtime["device_type"] == "npu" and (not eager_transformers):
                if not (
                    environment.get("HCCL_IF_BASE_PORT")
                    or environment.get("HCCL_HOST_SOCKET_PORT_RANGE")
                ):
                    base = available_hccl_block(hccl_blocks)
                    hccl_blocks.add(base)
                    environment["HCCL_IF_BASE_PORT"] = str(base)
                print(
                    f"HCCL shard {index}: base={environment.get('HCCL_IF_BASE_PORT')} host_range={environment.get('HCCL_HOST_SOCKET_PORT_RANGE')}",
                    file=stream,
                    flush=True,
                )
            environment.pop("NPROC_PER_NODE", None)
            environment["PYTHONUNBUFFERED"] = "1"
            command = [sys.executable, "-m", __name__, str(path)]
            process = stack.enter_context(
                managed_process(
                    command,
                    cwd=REPOSITORY_ROOT,
                    env=environment,
                    stdout=stream,
                    stderr=-2,
                    text=True,
                )
            )
            pending.append((index, process))
            print(
                f"Evaluation shard {index}: devices={devices} TP={len(devices)} requests={len(assigned)}",
                flush=True,
            )
        while pending:
            for counter in counters:
                stream_counter = counter[0]
                while True:
                    offset = stream_counter.tell()
                    line = stream_counter.readline()
                    if not line.endswith("\n"):
                        stream_counter.seek(offset)
                        break
                    counter[1] = int(line)
            completed = sum((counter[1] for counter in counters))
            if completed < len(requests):
                progress.update(completed)
            for index, process in list(pending):
                code = process.poll()
                if code is not None:
                    if code != 0:
                        failure = (index, code, completed)
                        break
                    pending.remove((index, process))
            if failure is not None:
                break
            if pending:
                time.sleep(0.2)
    if failure is not None:
        return (None, failure)
    result = merge_predictions(
        requests, plans, [json.loads(p.read_text(encoding="utf-8")) for p in outputs]
    )
    output_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    progress.update(len(result), "Verified predictions")
    return (result, None)


def worker(path):
    from swift import InferRequest, RequestConfig

    from ..scoring.llava_phi import SWIFT_TEMPLATE

    values = json.loads(Path(path).read_text(encoding="utf-8"))
    config = values["config"]
    print(
        f"Evaluation worker: loading model; TP={config['engine']['tensor_parallel_size']}",
        flush=True,
    )

    if config.get("backend") == "transformers_eager":
        import torch

        device_type = config["device_type"]
        if device_type == "npu":
            __import__("torch_npu")
            torch.npu.set_device(0)
        from swift.infer_engine import TransformersEngine
        from transformers import set_seed

        if config["engine"].get("template_type") == SWIFT_TEMPLATE:
            __import__("recipe_sandbox.autoselection_vl.training.llava_phi_plugin")
        options = config["engine"]
        engine = TransformersEngine(
            str(values["checkpoint"]),
            model_type=options.get("model_type"),
            template_type=options.get("template_type"),
            attn_impl="eager",
            device_map={"": f"{device_type}:0"},
            max_batch_size=1,
        )
        engine.max_model_len = engine.template.max_length = options["max_model_len"]
        if options.get("template_type") in ("gemma3_vision", "phi3_vision"):
            engine.template.max_length -= 1
        engine.template.truncation_strategy = "raise"
        engine.strict = False

        set_seed(config["generation"]["seed"])
        label = (
            "LLaVA" if options.get("template_type") == SWIFT_TEMPLATE else options.get("model_type")
        )
        print(
            f"{label} inference ready: Transformers eager, one {device_type.upper()} per worker",
            flush=True,
        )
    elif config["engine"].get("template_type") == SWIFT_TEMPLATE:
        from swift.infer_engine import VllmEngine

        from ..training.llava_phi_plugin import MaxLengthError

        class LlavaEngine(VllmEngine):

            def _get_num_tokens(self, inputs):
                return self.template.expanded_vllm_length(inputs)

            def _batch_encode(self, infer_requests, strict):
                inputs, errors = super()._batch_encode(infer_requests, strict=False)
                for _, error in errors:
                    if not isinstance(error, MaxLengthError):
                        raise error
                return (inputs, errors)

        engine = LlavaEngine(str(values["checkpoint"]), **config["engine"])

    else:
        from swift.infer_engine import VllmEngine

        engine = VllmEngine(str(values["checkpoint"]), **config["engine"])
    request_config = RequestConfig(**config["generation"])
    requests = values["requests"]
    result = []
    size = 1 if config.get("backend") == "transformers_eager" else config["batch_size"]
    if not isinstance(size, int) or size < 1:
        raise ValueError("Invalid batch size")
    for start in range(0, len(requests), size):
        batch = requests[start : start + size]
        outputs = engine.infer(
            [InferRequest(**r["input"]) for r in batch], request_config=request_config
        )
        if len(outputs) != len(batch):
            raise ValueError("Prediction count mismatch")
        for request, output in zip(batch, outputs):

            if isinstance(output, Exception):
                raise output
            prediction = _response_text(output)
            result.append(
                {"benchmark": request["benchmark"], "id": request["id"], "prediction": prediction}
            )
        if values.get("progress"):
            with Path(values["progress"]).open("a", encoding="utf-8") as stream:
                stream.write(f"{len(result)}\n")
    Path(values["output"]).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    worker(sys.argv[1])
