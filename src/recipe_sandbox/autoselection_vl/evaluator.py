from statistics import fmean

from .evaluation.run import evaluate
from .feedback import summarize_observations
from .training.reward_feedback import summarize_rewards
from .training.runner import train


class MultimodalEvaluator:
    def __init__(self, pool, config, training, main, root, trainer=train, evaluation=evaluate):
        self.pool, self.config, self.training = pool, config, training
        self.main, self.root = main, root
        self.trainer, self.evaluation = trainer, evaluation

    def evaluate(self, recipe, ids):
        """Train a fresh candidate and evaluate Main once."""
        path = self.root / "candidates" / recipe.recipe_name
        path.mkdir(parents=True, exist_ok=False)
        data = self.pool.materialize(ids, path / "selected.jsonl")
        mode = self.config["mode"]
        runtime = self.config["runtime"]
        settings = dict(
            self.training,
            record_sample_feedback=mode == "sft",
            record_reward_feedback=mode == "grpo",
        )
        model = path / "model"
        checkpoint = self.trainer(mode, settings, runtime, data, model, path / "training.log")
        if mode == "sft":
            observed = summarize_observations(model / "sample_feedback", recipe.recipe_name)
        else:
            observed = summarize_rewards(
                model / "reward_feedback", recipe.recipe_name, set(ids), len(runtime["devices"])
            )
        if not observed or set(observed) - set(ids):
            raise ValueError("Invalid feedback identity")
        scores, _ = self.evaluation(
            checkpoint, self.main, self.config["evaluation"], runtime, path / "main"
        )
        if set(scores) != {b.name for b in self.main}:
            raise ValueError("Incomplete Main feedback")
        return (
            dict(score=100 * fmean(scores.values()), scores=scores, checkpoint=str(checkpoint)),
            observed,
        )
