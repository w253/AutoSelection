import math

from recipe_sandbox.operators import OperatorRegistry, TruncateSamplesOperator
from recipe_sandbox.pipeline.recipe_executor import build_default_operator_registry


class FractionTruncate(TruncateSamplesOperator):

    def __init__(self, **config):
        if config.get("seed") is None:
            config = {**config, "seed": self.default_seed}
        super().__init__(**config)

    def transform(self, dataset):
        if "retain_fraction" in self.config:
            fraction = float(self.config["retain_fraction"])
            if (
                not math.isfinite(fraction)
                or not 0 < fraction <= 1
                or "total_samples" in self.config
            ):
                raise ValueError("retain_fraction must be in (0,1] without total_samples")
            self.config = {**self.config, "total_samples": max(1, int(len(dataset) * fraction))}
        return super().transform(dataset)


from .pool_reference import PoolReference, RankFilter


def build_registry(names, seed, pool, benchmarks, agent):
    reference = PoolReference(pool, benchmarks, names)
    registry = OperatorRegistry()

    class Truncate(FractionTruncate):
        default_seed = seed

    registry.register_many([Truncate] if "truncate_samples" in names else [])
    for name in names:
        if name == "truncate_samples":
            continue
        if name == "union":
            registry.register(build_default_operator_registry().get(name))
        elif name == "semdedup":
            from .agent_semdedup import CachedSemDedup, ClusterCache

            cache = ClusterCache(
                agent["semdedup_clusters"],
                pool,
                seed,
                agent["cache_bytes"],
                agent["cache_bytes"],
                agent["similarity_block_size"],
            )
            registry.register(type("SeededSemDedup", (CachedSemDedup,), dict(cluster_cache=cache)))
        else:
            registry.register(
                type("FixedRankFilter", (RankFilter,), dict(name=name, reference=reference))
            )
    return registry
