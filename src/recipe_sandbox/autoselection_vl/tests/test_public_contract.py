import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from recipe_sandbox.autoselection_vl.agent_revisions import apply_changes
from recipe_sandbox.autoselection_vl.agent_workflow import proposal
from recipe_sandbox.autoselection_vl.benchmarks.spec import Benchmark, load_benchmarks
from recipe_sandbox.autoselection_vl.config import checked, new_output, selection, template
from recipe_sandbox.autoselection_vl.data.pool import FixedPool
from recipe_sandbox.autoselection_vl.evaluation.run import evaluate
from recipe_sandbox.autoselection_vl.executor import Executor, InsufficientSamples
from recipe_sandbox.autoselection_vl.intervals import midrank
from recipe_sandbox.autoselection_vl.search import search_loop
from recipe_sandbox.autoselection_vl.training.reward import user_rewards
from recipe_sandbox.autoselection_vl.training.reward_feedback import summarize_rewards


def test_empty_templates(tmp_path):
    def empty(v):
        return all(empty(x) for x in v.values()) if isinstance(v, dict) else v is None or v == []

    for name in ("run", "sae", "sft", "grpo"):
        assert empty(template(name))
        with pytest.raises(ValueError):
            checked({"unknown": True}, template(name))
    with pytest.raises(ValueError):
        selection({"limit": None}, "all", "limit")
    with pytest.raises(FileExistsError):
        new_output(tmp_path)


def test_user_reward(tmp_path):
    assert user_rewards(lambda **kw: [-2, 3], ["a", "b"], ["x", "x"]) == [-2, 3]
    for invalid in ([0], [0, float("nan")]):
        with pytest.raises(ValueError):
            user_rewards(lambda **kw: invalid, ["a", "b"], ["x", "y"])
    (tmp_path / "rank-0.jsonl").write_text('["x",-2]\n["x",4]\n')
    assert summarize_rewards(tmp_path, "r", {"x"}, 1)["x"][0]["reward"] == 1


def test_revisions_are_atomic():
    original = [
        dict(
            round=1,
            report=dict(
                observations=[dict(explanation="old", score=71, ids=["a"], steps=["filter"])]
            ),
        )
    ]
    view = deepcopy(original)
    change = dict(report_round=1, item=1, explanation="updated", evaluation=1, reason="evidence")
    for invalid in [
        dict(change, score=99),
        dict(change, item=2),
        dict(change, evaluation=2),
        change,
    ]:
        with pytest.raises(ValueError):
            apply_changes([change, invalid], view, {1})
        assert view == original
    apply_changes([change], view, {1})
    item = view[0]["report"]["observations"][0]
    assert (item["score"], item["ids"], item["steps"], item["explanation"]) == (
        71,
        ["a"],
        ["filter"],
        "updated",
    )
    assert original[0]["report"]["observations"][0]["explanation"] == "old"


def test_single_evaluation(tmp_path):
    def task(name, values):
        return Benchmark(
            name,
            "main",
            dict(message_builder=lambda r, p: r, params={}, scorer=lambda pred, r, p: pred),
            tuple(dict(id=str(i), answer=x) for i, x in enumerate(values)),
            (),
        )

    calls = []

    def predict(_, requests, *args):
        calls.append(len(requests))
        return [dict(**row, prediction=row["input"]["answer"]) for row in requests]

    tasks = [task("left", [1]), task("right", [0, 0, 0])]
    scores, _ = evaluate(None, tasks, {}, {}, tmp_path, inference=predict)
    assert json.loads((tmp_path / "aggregate.json").read_text()) == {"mean": 0.5, "tasks": 2}
    assert calls == [4] and sum(scores.values()) / len(scores) == 0.5
    with pytest.raises(ValueError):
        evaluate(None, tasks, {}, {}, tmp_path, inference=lambda *args: [])
    path = tmp_path / "test.jsonl"
    path.write_text('{"id":"r"}')
    spec = dict(
        name="sample", eval=str(path), message_builder=lambda *a: None, scorer=lambda *a: None
    )
    assert load_benchmarks({"ood": [spec]}, "ood")[0] == []
    with pytest.raises(ValueError):
        load_benchmarks({"main": [spec], "ood": [dict(spec, name="other")]})


@pytest.fixture
def setup_pool(tmp_path):
    path = tmp_path / "samples.jsonl"
    records = [
        {
            "id": str(i),
            "messages": [
                dict(role="user", content="question"),
                dict(role="assistant", content="response"),
            ],
        }
        for i in range(16)
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    pool = FixedPool.from_config(dict(sources=[str(path)], all=True))
    for i, s in enumerate(pool.samples):
        s.metadata.extra.update(ifd=dict(score=i), varentropy=dict(score=i))
    cfg = dict(
        mode="sft",
        scoring=dict(base_model="toy"),
        seed=7,
        operators=["ifd_filter", "varentropy_filter", "historical_loss_filter"],
        search=dict(
            agent=dict(
                proposals_per_round=1, tool_limits=dict(inspect_recipe=1, inspect_distribution=1)
            ),
            min_viable_samples=1,
            n_lhs_seeds=1,
            max_evaluations=2,
            k_exploration=1,
            stagnation_patience=1,
        ),
        llm=dict(max_attempts=1),
    )
    return cfg, pool, Executor(tmp_path, pool, None, [], cfg)


def test_small_pool(setup_pool, tmp_path):
    cfg, pool, executor = setup_pool
    steps = [
        dict(operator=op, params=dict(fraction=value, descending=True))
        for op, value in zip(cfg["operators"], [0.75, 0.5])
    ]
    r = proposal("first", steps, cfg["operators"], {}, None)
    before = deepcopy(pool.samples[0].metadata)
    ids = executor.run(r, {})
    assert ids == [str(i) for i in range(8, 16)]
    assert pool.samples[0].metadata == before
    assert (
        len(json.loads((tmp_path / "recipes" / "first" / "trace.json").read_text())["steps"]) == 2
    )
    assert list(midrank([2, 2, 1])) == pytest.approx([2 / 3, 2 / 3, 1 / 6])
    executor.minimum = 9
    with pytest.raises(InsufficientSamples):
        executor.run(r, {})
    with pytest.raises(ValueError):
        pool.materialize(["1", "1"], tmp_path / "dup")
    with pytest.raises(KeyError):
        pool.materialize(["unknown"], tmp_path / "bad")


def test_search(setup_pool, tmp_path):
    cfg, pool, executor = setup_pool
    history = []

    class FakeClient:
        def converse(self, messages, tools):
            context = json.loads(messages[1]["content"])
            assert context["history"][0]["score"] == 51
            name = tools[0]["function"]["name"]
            args = {
                "summarize": {"analysis": "Explore"},
                "inspect_recipe": {
                    "steps": [
                        dict(
                            operator="historical_loss_filter",
                            params=dict(fraction=1, descending=True),
                        )
                    ]
                },
                "submit_workflow_result": {
                    "selected": "round_1_proposal_1",
                    "explanations": ["Coverage"],
                },
            }[name]
            return SimpleNamespace(
                tool_calls=[
                    SimpleNamespace(function=SimpleNamespace(name=name, arguments=json.dumps(args)))
                ]
            )

    class Evaluator:
        def evaluate(self, recipe, ids):
            history.append(ids)
            return dict(score=50 + len(history), scores={"task": 0.5}, checkpoint="toy"), {
                i: [{"loss": 1}] for i in ids
            }

    result = search_loop(cfg, pool, executor, Evaluator(), FakeClient(), tmp_path)
    assert len(history) == 2 and result["score"] == 52
    assert len(history[-1]) == len(pool.samples)


def test_failed_candidate_stops_without_retry(setup_pool, tmp_path):
    cfg, pool, executor = setup_pool

    class Failure:
        calls = 0

        def evaluate(self, recipe, ids):
            self.calls += 1
            raise RuntimeError("Unavailable")

    failure = Failure()
    with pytest.raises(RuntimeError, match="Unavailable"):
        search_loop(cfg, pool, executor, failure, None, tmp_path)
    assert failure.calls == 1
    assert json.loads((tmp_path / "budget.json").read_text())["completed"] == 0


@pytest.mark.parametrize("ood_score", [0.0, 1.0])
def test_final_ood_only(tmp_path, setup_pool, monkeypatch, ood_score):
    from recipe_sandbox.autoselection_vl import evaluator, llm, search
    from recipe_sandbox.autoselection_vl.evaluation import run as evaluation
    from recipe_sandbox.autoselection_vl.scoring import cache_adapter

    config, pool, _ = setup_pool
    config.update(output_dir=str(tmp_path / "new"), evaluation={}, runtime={"devices": [0]})
    config["search"]["n_lhs_seeds"] = 2
    calls = []

    def train(stage, settings, runtime, dataset, output, log):
        observed = output / "sample_feedback"
        observed.mkdir(parents=True)
        rows = [json.loads(line) for line in dataset.read_text().splitlines()]
        (observed / "rank-0.jsonl").write_text(
            "".join(
                json.dumps(dict(sample_id=r["id"], epochs=1, loss_sum=1, tokens=1)) + "\n"
                for r in rows
            )
        )
        return output

    def measure(checkpoint, tasks, config, runtime, directory):
        role = tasks[0].name
        calls.append((role, str(checkpoint)))
        return {role: ood_score if role == "ood" else 1 / len(calls)}, None

    real = evaluator.MultimodalEvaluator
    monkeypatch.setattr(llm, "RecipeLLMClient", lambda _: None)
    monkeypatch.setattr(cache_adapter, "prepare_metrics", lambda *a: None)
    monkeypatch.setattr(
        evaluator, "MultimodalEvaluator", lambda *a: real(*a, trainer=train, evaluation=measure)
    )
    monkeypatch.setattr(evaluation, "evaluate", measure)
    winner = search.run(
        config, {}, pool, [SimpleNamespace(name="main")], [SimpleNamespace(name="ood")]
    )
    assert [c[0] for c in calls] == ["main", "main", "ood"]
    assert winner["checkpoint"] == calls[0][1] == calls[-1][1]


def test_semantic_dedup_and_union(tmp_path, setup_pool):
    config, pool, _ = setup_pool
    config["operators"].extend(["union", "semdedup"])
    config["search"]["agent"].update(semdedup_clusters=1, cache_bytes=1024, similarity_block_size=2)
    for i, s in enumerate(pool.samples):
        s.metadata.extra["sae_topk"] = {"indices": [i % 2], "values": [1.0]}
    executor = Executor(tmp_path, pool, None, [], config)
    steps = [dict(operator="semdedup", params={"cosine_threshold": 0.8})]
    first = proposal("selected", steps, config["operators"], {}, 1)
    assert executor.run(first, {}) == ["0", "1"]
    second = proposal(
        "combined",
        [
            dict(operator="ifd_filter", params=dict(fraction=0.5, descending=True)),
            dict(operator="union", params=dict(source_recipe="selected")),
        ],
        config["operators"],
        {"selected"},
        1,
    )
    assert set(executor.run(second, {})) == {"0", "1"} | {str(i) for i in range(8, 16)}
