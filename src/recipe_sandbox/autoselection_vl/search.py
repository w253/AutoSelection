import json
import math

from .benchmarks.spec import load_benchmarks
from .config import (
    check_runtime,
    checked,
    fields,
    load_yaml,
    new_output,
    positive,
    repository_path,
    selection,
    template,
)
from .training.config import load_training_config


def load_run(path, purpose, role=None):
    """Validate the selected command before creating output or loading models."""
    config = checked(load_yaml(path), template("run"))
    keys = "seed output_dir runtime.devices runtime.device_type"
    if purpose != "evaluate":
        keys += " mode training_config data.sources"
    if purpose != "train":
        keys += " evaluation.batch_size evaluation.engine.tensor_parallel_size evaluation.engine.max_model_len evaluation.generation.max_tokens"
    if purpose == "search":
        keys += " operators scoring.sae_path scoring.sae_token_batch_size scoring.varentropy_token_chunk_size scoring.sample_top_k search.max_evaluations search.n_lhs_seeds search.stagnation_patience search.min_viable_samples search.k_exploration search.agent.proposals_per_round search.agent.tool_limits.inspect_recipe search.agent.tool_limits.inspect_distribution llm.model llm.base_url llm.api_key_env llm.max_attempts llm.timeout_seconds"
    fields(config, keys)
    runtime = config["runtime"]
    check_runtime(runtime)
    seed = config["seed"]
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Expected an unsigned seed")
    if repository_path(config["output_dir"]).exists():
        raise ValueError("Choose a new output directory")
    training = None
    main, ood = [], []
    if purpose != "train":
        ev = config["evaluation"]
        positive(ev, "batch_size")
        positive(ev["engine"], "tensor_parallel_size max_model_len")
        positive(ev["generation"], "max_tokens")
        if ev.get("backend") not in (None, "vllm", "transformers_eager"):
            raise ValueError("Unknown evaluation backend")
        for section in ("engine", "generation"):
            ev[section] = {k: v for k, v in ev[section].items() if v is not None}
            ev[section]["seed"] = seed
        main, ood = load_benchmarks(config["benchmarks"], role if purpose == "evaluate" else None)
    if purpose != "evaluate":
        selection(config["data"], "all", "limit")
        training = load_training_config(config["mode"], config["training_config"])
        training.update(seed=seed, data_seed=seed)
        if config["mode"] == "grpo":
            devices = len(runtime["devices"])
            batch = (
                training["per_device_train_batch_size"]
                * training["gradient_accumulation_steps"]
                * devices
            )
            if batch % training["num_generations"]:
                raise ValueError("Generation count must divide the global batch")
            if (
                training.get("use_vllm")
                and training["vllm_mode"] == "colocate"
                and devices % training["vllm_tensor_parallel_size"]
            ):
                raise ValueError("Rollout parallelism must divide the device count")
    if purpose == "search":
        from .warmup import warmup_space

        names = config["operators"]
        metric = "historical_loss_filter" if config["mode"] == "sft" else "historical_reward_filter"
        allowed = {
            "ifd_filter",
            "varentropy_filter",
            "truncate_samples",
            "mona_filter",
            "semdedup",
            "union",
            metric,
        }
        if (
            not isinstance(names, list)
            or len(names) != len(set(names))
            or set(names) - allowed
            or metric not in names
        ):
            raise ValueError(f"Select unique operators from {sorted(allowed)}, including {metric}")
        warmup_space(names)
        if config["mode"] == "sft":
            positive(training, "loss_chunk_size")
        if "mona_filter" in names and not all(b.prototype for b in main):
            raise ValueError("MONA needs Main prototypes")
        options = config["search"]
        agent = options["agent"]
        positive(options, "max_evaluations n_lhs_seeds stagnation_patience min_viable_samples")
        positive(agent, "proposals_per_round")
        positive(agent["tool_limits"], "inspect_recipe inspect_distribution")
        if "semdedup" in names:
            positive(agent, "semdedup_clusters cache_bytes similarity_block_size")
        if agent["proposals_per_round"] > agent["tool_limits"]["inspect_recipe"]:
            raise ValueError("Proposal count exceeds inspection budget")
        if (
            options["n_lhs_seeds"] > options["max_evaluations"]
            or not math.isfinite(options["k_exploration"])
            or options["k_exploration"] < 0
        ):
            raise ValueError("Invalid search budget or exploration")
        positive(config["llm"], "max_attempts")
        config["llm"]["seed"] = seed
        scoring = config["scoring"]
        positive(scoring, "sae_token_batch_size varentropy_token_chunk_size sample_top_k")
        scoring["base_model"] = training["model_path"]
        scoring["sae_path"] = str(repository_path(scoring["sae_path"]))
        from .scoring.sae_artifacts import load_sae_artifact_contract

        artifact = load_sae_artifact_contract(scoring["sae_path"])
        if artifact.metadata["input_policy"].get("include_answers") is not True:
            raise ValueError("Search requires an encoder trained with answers")
        model = load_yaml(repository_path(training["model_path"]) / "config.json")
        kind = model["model_type"]
        expected = {"internvl_chat": "internvl2_5", "qwen2_5_vl_text": "qwen2_5_vl"}.get(kind, kind)
        if artifact.metadata.get("adapter") != expected:
            raise ValueError("Encoder and model families differ")

        if scoring["sae_max_length"] is None:
            scoring.pop("sae_max_length")
        else:
            positive(scoring, "sae_max_length")
        devices = [f"{runtime['device_type']}:{i}" for i in runtime["devices"]]
        if scoring["device"] is not None:
            if scoring["device"] not in devices:
                raise ValueError("Scoring device is outside runtime.devices")
            devices = [scoring["device"]]
        scoring.update(device=devices[0], devices=devices)
    return config, training, main, ood


def search_loop(config, pool, executor, evaluator, client, root):
    """Use completed Main evaluations to fit the surrogate and choose a winner."""
    from .agent_context import describe
    from .agent_workflow import Workflow
    from .feedback import TrainingFeedback
    from .feedback_search import FeedbackSurrogate
    from .warmup import generate

    opts = config["search"]
    gp = FeedbackSurrogate(operator_order=config["operators"])
    gp.model.random_state = config["seed"]
    feedback = TrainingFeedback(config["mode"])
    workflow = Workflow(client, executor, feedback, gp, config)
    recipes = []
    completed = []
    history = []

    def measure(recipe, ids):
        result, observed = evaluator.evaluate(recipe, ids)
        if not math.isfinite(result["score"]):
            raise ValueError("Invalid Main score")
        name = recipe.recipe_name
        feedback.add(name, observed)
        workflow.observed[name] = frozenset(ids)
        recipes.append(recipe)
        completed.append(dict(name=name, **result))
        history.append(
            dict(
                evaluation=len(recipes),
                name=name,
                steps=describe(recipe),
                size=len(ids),
                score=result["score"],
                tasks=result["scores"],
            )
        )
        (root / "history.json").write_text(json.dumps(history, indent=2), encoding="utf8")

    def best():
        return max(completed, key=lambda x: x["score"])

    try:
        for seed in generate(
            config["operators"], config["seed"], opts["n_lhs_seeds"], len(pool.samples)
        ):
            measure(seed, executor.run(seed, {}))
        stalled = 0
        while len(completed) < opts["max_evaluations"]:
            gp.fit(recipes, [r["score"] for r in completed])
            parent = best()
            reseed = stalled >= opts["stagnation_patience"]
            if reseed:
                stalled = 0
            candidate, ids = workflow.run(
                len(workflow.reports) + 1,
                history,
                parent["name"],
                reseed,
                opts["max_evaluations"] - len(completed),
            )
            measure(candidate, ids)
            stalled = stalled + 1 if best() is parent else 0
            (root / "reports.json").write_text(
                json.dumps(dict(original=workflow.originals, view=workflow.reports), indent=2),
                encoding="utf8",
            )
    finally:
        (root / "budget.json").write_text(
            json.dumps(dict(completed=len(completed), requested=opts["max_evaluations"])),
            encoding="utf8",
        )
    return best()


def run(config, training, pool, main, ood):
    from .evaluation.run import evaluate
    from .evaluator import MultimodalEvaluator
    from .executor import Executor
    from .llm import RecipeLLMClient
    from .scoring.cache_adapter import prepare_metrics

    client = RecipeLLMClient(config["llm"])
    root = new_output(config["output_dir"])
    cache = prepare_metrics(
        pool,
        main if "mona_filter" in config["operators"] else [],
        config["scoring"],
        training,
        root / "metrics",
    )
    executor = Executor(root, pool, cache, main, config)
    evaluator = MultimodalEvaluator(pool, config, training, main, root)
    winner = search_loop(config, pool, executor, evaluator, client, root)
    (root / "best.json").write_text(json.dumps(winner, indent=2), encoding="utf8")
    if ood:
        evaluate(winner["checkpoint"], ood, config["evaluation"], config["runtime"], root / "ood")
    return winner
