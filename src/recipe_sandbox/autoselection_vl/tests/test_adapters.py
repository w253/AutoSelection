import pytest
from recipe_sandbox.autoselection_vl.evaluation.parallel import (
    device_groups,
    merge_predictions,
    split_requests,
)
from recipe_sandbox.autoselection_vl.sae.launcher import FAMILIES
from recipe_sandbox.autoselection_vl.scoring.metric_inputs import training_metric_conversation
from recipe_sandbox.autoselection_vl.training.config import model_options


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_backend(family):
    result = model_options(dict(model_type="internvl_chat" if family == "internvl2_5" else family))
    if family in {"gemma3", "phi3_v", "llava"}:
        assert result["template"] and result["model_type"]
    if family == "internvl2_5":
        assert result["model_type"] == family
    if family.startswith("qwen"):
        assert result == {}


def test_device_contract():
    groups = device_groups(1, [0, 1], {})
    requests = [dict(id=str(i), benchmark="toy") for i in range(3)]
    plans = split_requests(requests, groups)
    assert merge_predictions(requests, plans, [r for g, r in plans]) == requests
    with pytest.raises(ValueError):
        merge_predictions(requests, plans, [[], []])
    with pytest.raises(ValueError):
        device_groups(2, [0, 1], dict(hidden_size=3))


def test_image_count(tmp_path):
    image = tmp_path / "image"
    image.touch()
    row = dict(
        id="a",
        images=[str(image)],
        messages=[dict(role="user", content="<image> Describe.")],
        solution="sample",
    )
    assert training_metric_conversation(row).answers == ("sample",)
    row["messages"][0]["content"] = "Missing"
    with pytest.raises(ValueError):
        training_metric_conversation(row)


def test_multiturn_grpo(tmp_path):
    from recipe_sandbox.autoselection_vl.training.data import training_record

    image = tmp_path / "image"
    image.touch()
    row = dict(
        id="turns",
        images=[str(image)],
        messages=[
            dict(role="user", content="<image> What is it?"),
            dict(role="assistant", content="A tree."),
            dict(role="user", content="What color?"),
        ],
        solution="Green.",
    )
    conversation = training_metric_conversation(row)
    assert conversation.answers == ("A tree.", "Green.")
    assert conversation.messages[-1]["content"] == "Green."
    assert training_record(row, "grpo")["messages"][-1]["role"] == "user"
    with pytest.raises(ValueError):
        training_record(dict(row, solution=" "), "grpo")


def test_grpo_preflight(tmp_path):
    import json
    from recipe_sandbox.autoselection_vl.training.config import load_training_config

    config = dict(
        model_path=str(tmp_path),
        train_type="full",
        num_train_epochs=1,
        learning_rate=1.0,
        max_length=1,
        max_pixels=1,
        attn_impl="eager",
        torch_dtype="float32",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        max_completion_length=1,
        num_generations=2,
        use_vllm=True,
        vllm_mode="colocate",
        reward_function="builtins:sum",
    )
    path = tmp_path / "stage.yaml"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="tensor_parallel_size"):
        load_training_config("grpo", path)
    path.write_text(json.dumps(dict(config, train_type="adapter")))
    with pytest.raises(ValueError, match="full training"):
        load_training_config("grpo", path)
