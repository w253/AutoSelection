import json
from copy import deepcopy

from recipe_sandbox.pipeline.task_config import RecipeConfig, RecipeStepConfig

from .agent_context import describe, distribution, prompts, tool
from .agent_revisions import REVISION_TOOL, apply_changes
from .executor import InsufficientSamples
from .pool_reference import METRICS

TEXT = {"type": "string"}
PARAMS = {
    "truncate_samples": {"total_samples": {"type": "integer", "minimum": 1}},
    "union": {"source_recipe": TEXT},
    "semdedup": {"cosine_threshold": {"type": "number", "minimum": 0, "maximum": 1}},
}
RANK = {
    "fraction": {"type": "number", "minimum": 0, "maximum": 1},
    "descending": {"type": "boolean"},
}


def schema(names):
    variants = []
    for op in names:
        keys = PARAMS.get(op, RANK)
        params = dict(
            type="object", properties=keys, required=list(keys), additionalProperties=False
        )
        variants.append(
            dict(
                type="object",
                properties={"operator": {"type": "string", "enum": [op]}, "params": params},
                required=["operator", "params"],
                additionalProperties=False,
            )
        )
    return tool(
        "inspect_recipe",
        "Run an ordered candidate on the fixed pool.",
        steps={"type": "array", "minItems": 1, "items": {"oneOf": variants}},
    )


def proposal(name, steps, allowed, history, clusters):
    """Validate an ordered recipe against the available operators and history."""
    if not isinstance(steps, list) or not steps:
        raise ValueError("Expected steps")
    recipe = RecipeConfig(enabled=True, recipe_name=name)
    for step in steps:
        if (
            not isinstance(step, dict)
            or set(step) != {"operator", "params"}
            or step["operator"] not in allowed
        ):
            raise ValueError("Unknown operator or fields")
        op = step["operator"]
        params = dict(step["params"])
        spec = PARAMS.get(op, RANK)
        if set(params) != set(spec):
            raise ValueError(f"Expected {list(spec)} for {op}")
        for k, v in params.items():
            kind = spec[k]["type"]
            if kind == "number" and (type(v) not in (float, int) or not 0 <= v <= 1):
                raise ValueError(k)
            if kind == "integer" and (type(v) is not int or v < 1):
                raise ValueError(k)
            if kind == "boolean" and type(v) is not bool:
                raise ValueError(k)
        if op == "union" and params["source_recipe"] not in history:
            raise ValueError("Unknown source recipe")
        if op == "semdedup":
            params["num_clusters"] = clusters
        recipe.steps.append(RecipeStepConfig(operator=op, params=params))
    return recipe


class Workflow:
    def __init__(self, client, executor, feedback, surrogate, config):
        self.client, self.executor, self.feedback, self.gp = client, executor, feedback, surrogate
        self.options = config["search"]["agent"]
        self.exploration = config["search"]["k_exploration"]
        self.attempts = config["llm"]["max_attempts"]
        self.prompts = prompts()
        self.reports = []
        self.originals = []
        self.observed = {}
        self.metrics = {
            name: [s.metadata.extra[key]["score"] for s in executor._cached_train_samples]
            for name, key in METRICS.items()
            if name in executor.registry
        }
        for task in executor._cached_train_samples[0].metadata.extra.get("mona_scores", {}):
            self.metrics["mona_" + task] = [
                s.metadata.extra["mona_scores"][task] for s in executor._cached_train_samples
            ]

    def stage(self, role, context, tools, handle, limit):
        """Exchange tool calls within the stage budget."""
        messages = [
            {"role": "system", "content": self.prompts["system"] + " " + self.prompts[role]},
            {"role": "user", "content": json.dumps(context, allow_nan=False)},
        ]
        failures = 0
        for _ in range(limit + self.attempts):
            msg = self.client.converse(messages, tools)
            try:
                if not msg.tool_calls or len(msg.tool_calls) != 1:
                    raise ValueError("Call one tool")
                call = msg.tool_calls[0]
                name = call.function.name
                args = json.loads(call.function.arguments)
                available = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
                if (
                    name not in available
                    or not isinstance(args, dict)
                    or set(args) != set(available[name]["properties"])
                ):
                    raise ValueError("Invalid tool arguments")
                done, result = handle(name, args)
            except (ValueError, TypeError, KeyError) as error:
                failures += 1
                if failures >= self.attempts:
                    raise
                messages.append({"role": "user", "content": f"Correct this tool request: {error}"})
                continue
            if done:
                return result
            messages.extend(
                [
                    {
                        "role": "assistant",
                        "content": msg.content,
                        "tool_calls": [call.model_dump(exclude_none=True)],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(result, allow_nan=False),
                    },
                ]
            )
        raise ValueError(f"Agent did not finish {role}")

    def run(self, number, history, parent, reseed, budget):
        """Inspect proposals and select one distinct candidate for training."""
        snapshot = self.feedback.snapshot(parent)
        context = dict(
            history=history,
            parent=parent,
            feedback=self.feedback.prompt_summary(parent),
            reports=self.reports,
            budget=budget,
            operators=list(self.executor.registry.names()),
        )
        revised = False

        def summarize(name, args):
            nonlocal revised
            if name == "revise_explanations":
                if revised:
                    raise ValueError("Revision batch already submitted")
                apply_changes(args["changes"], self.reports, range(1, len(history) + 1))
                revised = True
                return False, self.reports
            if not isinstance(args["analysis"], str) or not args["analysis"].strip():
                raise ValueError("Empty analysis")
            return True, args["analysis"]

        summary = tool("summarize", "Record an analysis", analysis=TEXT)
        context["summary"] = self.stage(
            "summarizer",
            context,
            [summary] + ([REVISION_TOOL] if self.reports else []),
            summarize,
            2,
        )
        if reseed:
            context["direction"] = self.stage("reseeder", context, [summary], summarize, 1)
        candidates = {}
        tried = []
        limits = dict(self.options["tool_limits"])
        metrics = dict(self.metrics)
        metrics[self.feedback.metric] = [
            snapshot.get(s.sample_id) for s in self.executor._cached_train_samples
        ]
        context.update(
            metrics={k: distribution(v) for k, v in metrics.items()},
            limits=limits,
            target=self.options["proposals_per_round"],
        )
        used = set(self.observed.values())

        def inspect(name, args):
            if limits[name] <= 0:
                raise ValueError("Tool limit reached")
            limits[name] -= 1
            if name == "inspect_distribution":
                metric = args["metric"]
                selection = args["recipe"]
                ids = (
                    None
                    if selection == "pool"
                    else (
                        self.observed[selection]
                        if selection in self.observed
                        else set(candidates[selection][1])
                    )
                )
                values = [
                    v
                    for s, v in zip(self.executor._cached_train_samples, metrics[metric])
                    if ids is None or s.sample_id in ids
                ]
                return limits["inspect_recipe"] == 0, distribution(values)
            key = f"round_{number}_proposal_{len(tried)+1}"
            recipe = proposal(
                key,
                args["steps"],
                context["operators"],
                self.observed,
                self.options.get("semdedup_clusters"),
            )
            entry = dict(name=key, steps=describe(recipe), eligible=False)
            tried.append(entry)
            try:
                selected = self.executor.run(recipe, snapshot)
                identity = frozenset(selected)
                entry["size"] = len(selected)
                if identity in used:
                    entry["reason"] = "Duplicate selection"
                else:
                    mean, std = self.gp.predict([recipe])
                    entry.update(
                        eligible=True,
                        mean=float(mean[0]),
                        std=float(std[0]),
                        ucb=float(mean[0] + self.exploration * std[0]),
                    )
                    used.add(identity)
                    candidates[key] = (recipe, selected)
            except InsufficientSamples:
                entry["reason"] = "Insufficient samples"
            return len(candidates) >= context["target"] or not limits[name], entry

        self.stage(
            "proposer",
            context,
            [
                schema(context["operators"]),
                tool(
                    "inspect_distribution",
                    "Summarize a named metric for pool or a recipe.",
                    metric=TEXT,
                    recipe=TEXT,
                ),
            ],
            inspect,
            sum(limits.values()),
        )
        if not candidates:
            raise ValueError("No distinct eligible proposals")
        context["attempts"] = tried

        def select(name, args):
            choice = args["selected"]
            notes = args["explanations"]
            if (
                choice not in candidates
                or not isinstance(notes, list)
                or len(notes) != len(tried)
                or not all(isinstance(x, str) and x.strip() for x in notes)
            ):
                raise ValueError("Choose one eligible candidate and explain each attempt in order")
            return True, (choice, notes)

        submit = tool(
            "submit_workflow_result",
            "Select a candidate and explain every attempt in order.",
            selected=TEXT,
            explanations={"type": "array", "items": TEXT},
        )
        choice, notes = self.stage("formatter", context, [submit], select, 1)
        report = dict(
            round=number,
            selected=choice,
            report=dict(
                observations=[dict(**entry, explanation=note) for entry, note in zip(tried, notes)]
            ),
        )
        self.originals.append(deepcopy(report))
        self.reports.append(report)
        return candidates[choice]
