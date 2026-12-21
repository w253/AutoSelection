from recipe_sandbox.search.operator_policy import resolve_lhs_operator_space, resolve_operator_space
from recipe_sandbox.surrogate.lhs_sampler import generate_lhs_seeds


def warmup_space(names):
    """Exclude feedback operators from the initial recipes."""
    allowed = resolve_lhs_operator_space(
        resolve_operator_space(n for n in names if not n.startswith("historical_"))
    )
    if len(allowed) < 2:
        raise ValueError("Warmup needs at least two eligible operators")
    return allowed


def generate(names, seed, count, size):
    recipes = generate_lhs_seeds(
        "", n_samples=count, seed=seed, pool_size=size, allowed_operators=warmup_space(names)
    )
    for recipe in recipes:
        for step in recipe.steps:
            if "fraction" in step.params:
                step.params.setdefault("descending", True)
    return recipes
