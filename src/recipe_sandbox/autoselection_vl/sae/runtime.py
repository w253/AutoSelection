from ..config import check_runtime
from ..training.runner import runtime_environment


def build_runtime_environment(runtime):
    check_runtime(runtime)
    if runtime["device_type"] != "npu":
        raise ValueError("The distributed SAE trainer requires NPU devices")
    env = runtime_environment(runtime)
    env.update(SPARSIFY_DISABLE_TRITON="1", TOKENIZERS_PARALLELISM="false")
    return env
