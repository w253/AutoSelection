from copy import deepcopy
from dataclasses import replace

from recipe_sandbox.pipeline.recipe_executor import (
    DataStateComputer,
    RecipeDataBus,
    RecipeExecutionResult,
    RecipeExecutor,
)
from recipe_sandbox.pipeline.task_config import ModelConfig, TaskConfig
from recipe_sandbox.pipeline.task_manager import TaskManager

from .operators import build_registry


class InsufficientSamples(ValueError):
    pass


class Executor(RecipeExecutor):

    def __init__(self, root, pool, cache, benchmarks, config):
        task = TaskConfig(
            task_name="autoselection_vl",
            output_dir=str(root),
            model=ModelConfig(
                model_path=config["scoring"]["base_model"], d_sae=cache.d_sae if cache else None
            ),
        )
        registry = build_registry(
            config["operators"], config["seed"], pool.samples, benchmarks, config["search"]["agent"]
        )
        super().__init__(task, TaskManager(task), registry, cache, pool.samples)
        self.minimum = config["search"]["min_viable_samples"]

    def run(self, recipe, snapshot):
        """Execute every step on isolated sample metadata and reject undersized candidates."""
        if not recipe.steps:
            raise ValueError("Empty recipe")
        samples = [replace(s, metadata=deepcopy(s.metadata)) for s in self._cached_train_samples]
        ctx = dict(
            task_name=self.config.task_name,
            recipe_name=recipe.recipe_name,
            input_split=recipe.input_split,
            base_task_config=self.config,
            base_task_manager=self.manager,
            sparse_cache=self._sparse_cache,
            pool_samples=samples,
            training_feedback=snapshot,
        )
        bus = RecipeDataBus(samples, recipe.input_stage, recipe.input_split, ctx)
        computer = DataStateComputer(
            reference_dataset=samples,
            sparse_cache=self._sparse_cache,
            d_sae=self.config.model.d_sae,
        )
        state = computer.compute(samples)
        self.hooks.before_recipe(recipe=recipe, bus=bus, state=state)
        traces = []
        for index, step in enumerate(recipe.steps, 1):
            bus, state = self._apply_step(
                bus=bus,
                recipe=recipe,
                step=step,
                step_index=index,
                step_traces=traces,
                state_computer=computer,
                initial_state=state,
            )
            if len(bus.samples) < self.minimum:
                raise InsufficientSamples(recipe.recipe_name)
        name = recipe.recipe_name
        ids = self.manager.write_recipe_dataset_ids(name, bus.samples)
        trace = self.manager.write_recipe_trace(
            name, self._build_trace_payload(recipe, len(samples), bus.samples, traces)
        )
        manifest = self.manager.write_recipe_manifest(
            name, self._build_manifest_payload(recipe, len(samples), bus.samples, traces)
        )
        result = RecipeExecutionResult(
            name,
            len(samples),
            len(bus.samples),
            str(ids),
            str(manifest),
            str(trace),
            traces,
            traces[0]["state_before"],
            computer.compute(bus.samples).to_dict(),
        )
        self.hooks.after_recipe(recipe=recipe, result=result)
        return [s.sample_id for s in bus.samples]
