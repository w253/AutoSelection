from recipe_sandbox.operators.base import FilterOperator

from .intervals import midrank

METRICS = {"ifd_filter": "ifd", "varentropy_filter": "varentropy"}
HISTORICAL = {"historical_loss_filter", "historical_reward_filter"}


def rank(values):
    keys = list(values)
    return dict(zip(keys, map(float, midrank(list(values.values())))))


class PoolReference:

    def __init__(self, samples, benchmarks, names):
        """Freeze the ranks of the effective training pool."""
        self.columns = {}
        for name, metric in METRICS.items():
            if name in names:
                self.columns[name] = [
                    rank({s.sample_id: s.metadata.extra[metric]["score"] for s in samples})
                ]
        if "mona_filter" in names:
            self.columns["mona_filter"] = [
                rank({s.sample_id: s.metadata.extra["mona_scores"][b.name] for s in samples})
                for b in benchmarks
            ]

    def values(self, name, context):
        """Rank only observed samples for history-dependent filters."""
        return [rank(context["training_feedback"])] if name in HISTORICAL else self.columns[name]


class RankFilter(FilterOperator):
    def fit(self, dataset, task_context=None):
        super().fit(dataset, task_context)
        self.ranks = self.reference.values(self.name, self._runtime_context)
        return self

    def transform(self, dataset):
        fraction = self.config["fraction"]
        descending = self.config["descending"]
        if not 0 <= fraction <= 1 or type(descending) is not bool:
            raise ValueError("Invalid fraction or direction")

        def keep(sid):
            if self.name in HISTORICAL and sid not in self.ranks[0]:
                return True
            return any(
                (c[sid] >= 1 - fraction if descending else c[sid] <= fraction) for c in self.ranks
            )

        return [s for s in dataset if keep(s.sample_id)]
