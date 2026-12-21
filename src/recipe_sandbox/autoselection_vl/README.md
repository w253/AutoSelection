# AutoSelection-VL

AutoSelection-VL searches for an ordered sequence of data filters and set
operations for a vision-language model. Each candidate starts from the same
base model. The search compares candidates on the Main tasks and can evaluate
the winner once on separate out-of-distribution (OOD) tasks.

[Setup](#setup) · [Data](#data) · [Training](#training) · [Evaluation](#evaluation) · [SAE](#sae) · [Search](#search) · [Outputs](#outputs)

| Goal | Command | Inputs |
| --- | --- | --- |
| Check the installation | `--help` | Python and PyYAML |
| Check local inputs | `validate` | A configuration for the target command |
| Train on a pool you provide | `train` | Run file, SFT or GRPO settings, training records |
| Evaluate a model | `evaluate` | Run file, checkpoint, one task group |
| Train and export a sparse autoencoder | `sae` | SAE settings, images, conversations, model |
| Select a recipe | `search` | Training inputs, encoder, Main tasks, agent endpoint |

## Setup

Run commands from the [repository root](../../../README.md). The examples
use Bash. Use a separate Python environment with a compatible PyTorch build
for your accelerator. The distributed SAE trainer uses an NPU, `torch_npu`
and HCCL. Install the matching inference backend for your device if you use
vLLM. See [module dependencies](requirements-vlm.txt) for the Python packages.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
VL=src/recipe_sandbox/autoselection_vl
python -m pip install -r "$VL/requirements-vlm.txt"
python -m recipe_sandbox.autoselection_vl --help
```

For PowerShell, set the import path and module directory in the current shell.

```powershell
$env:PYTHONPATH = "$PWD\src;$env:PYTHONPATH"
$VL = "src/recipe_sandbox/autoselection_vl"
python -m recipe_sandbox.autoselection_vl --help
```

### Start with a local configuration

Copy the [templates](configs) to a working directory outside the repository.
They contain no selected data sources, model paths, search budgets or training
hyperparameters. Running validation on a blank file lists the missing inputs.

```bash
WORK="$HOME/autoselection-vl-work"
mkdir -p "$WORK"
cp -n "$VL"/configs/*.yaml "$WORK/"
python -m recipe_sandbox.autoselection_vl validate --config "$WORK/run.yaml"
```

The first check should report missing fields. Edit the copies. Relative
configuration paths, including `training_config` and task file paths, resolve
from the repository root. Absolute paths work as well. Write actual paths in
YAML. The loader does not expand shell variables. Give each execution a new
`output_dir`. Validation reads inputs without creating that directory.

Use `validate --for-command train`, `validate --for-command evaluate` or
`validate --for-command sae` to check only that operation. The default target
is `search`. Validation checks configuration and local input contracts. It
does not run a forward pass, contact the agent endpoint or test distributed
training. Callback references are imported during validation. Use trusted
modules available to the launcher and all workers.

## Data

### Training records

Set `data.sources` in [run.yaml](configs/run.yaml) to a list of JSONL files
or JSON arrays. The loader reads records in file order. Choose either
`data.all: true` with a null `limit` or a positive `data.limit` with `all`
unset or false. A limit takes the first records across the supplied sources.
Prepare any desired source mixture before calling the loader.

Use unique, nonempty string IDs. Each message contains `role` and `content`.
Image paths resolve relative to the file containing the record. Place one
`<image>` marker per image in the same order in the prompt. For search, each
record needs images and an answer. These examples assume you provide the
referenced image.

**SFT** ends with an assistant response.

```json
{
  "id": "shape-answer",
  "images": ["images/shape.png"],
  "messages": [
    {"role": "user", "content": "<image> What shape is shown?"},
    {"role": "assistant", "content": "A triangle."}
  ]
}
```

**GRPO** ends with a user message and supplies a separate reference answer.

```json
{
  "id": "shape-prompt",
  "images": ["images/shape.png"],
  "messages": [
    {"role": "user", "content": "<image> What shape is shown?"}
  ],
  "solution": "triangle"
}
```

Use one compact object per line for JSONL. The [text-only fixture](examples/synthetic.jsonl)
supports local checks of ordering and SFT formatting. Multimodal search
requires your own images.

## Training

In `run.yaml`, set `mode` to `sft` or `grpo`, point `training_config` to
the corresponding file and provide `seed`, `output_dir`, `runtime.device_type`,
`runtime.devices` and `data`. Use distinct, nonnegative device indices.
A standalone training run uses the supplied pool directly.

| Configuration | Fields to supply |
| --- | --- |
| [SFT](configs/sft.yaml) and [GRPO](configs/grpo.yaml) | `model_path`, `train_type`, `num_train_epochs`, `learning_rate`, `max_length`, `max_pixels`, `attn_impl`, `torch_dtype`, `per_device_train_batch_size` and `gradient_accumulation_steps` |
| SFT search | A positive `loss_chunk_size` for per-sample loss computation |
| GRPO | `reward_function`, `max_completion_length` and `num_generations` |
| GRPO with vLLM | Set `vllm_mode` when `use_vllm` is enabled. Colocated rollout also needs `vllm_tensor_parallel_size` |
| InternVL | Set `max_dynamic_patch` for image tiling |

Set `train_type` to `full`. The evaluator loads a complete saved model.
Point `model_path` to a local model directory containing `config.json`,
weights and processor files. The GRPO global batch is the product of the
per-device batch size, accumulation steps and device count. It must be
divisible by `num_generations`. The rollout parallel size must divide the
device count.

### Custom GRPO rewards

Provide a Python callable using `module:function` syntax. For example, use
`my_rewards:grade` if `my_rewards.py` is on `PYTHONPATH`. The callback
receives completions and an aligned sequence of input IDs. IDs can repeat
when several completions come from the same prompt. The backend passes
additional columns as keyword arguments.

```python
def grade(*, completions, sample_ids, **columns):
    """Return one finite numeric reward per completion, in input order."""
    raise NotImplementedError("Supply your task-specific reward function")
```

Replace the stub with your own implementation. The module checks length and
numeric validity before recording feedback. It supplies no default reward.
For each observed sample, the search uses its mean reward from the reference
candidate. SFT feedback uses token-weighted loss from the last observed epoch.

### Run training

```bash
python -m recipe_sandbox.autoselection_vl validate \
  --for-command train --config "$WORK/run.yaml"
python -m recipe_sandbox.autoselection_vl train --config "$WORK/run.yaml"
```

The train command prints the resulting model path. Set `CHECKPOINT` to that
path in your shell before evaluating it. Set a fresh output path in the run
file for the next command.

## Evaluation

Declare tasks under `benchmarks.main` and optionally `benchmarks.ood`. Use
unique task names made of letters, digits, underscores or hyphens. Keep IDs
and file paths disjoint across loaded partitions. A task entry can look like
this fragment of a user configuration.

```yaml
benchmarks:
  main:
    - name: shapes
      eval: inputs/held-out.jsonl
      message_builder: recipe_sandbox.autoselection_vl.evaluation.messages:vlm_text_input
      scorer: my_tasks:score
      params: {}
  ood: []
```

The provided [message builder](evaluation/messages.py) reads `images` and
`text_input` and prepends image markers. Each evaluation record also needs
an `id` and the fields your scorer uses. For example, a synthetic record is

```json
{"id":"held-out-circle","images":["circle.png"],"text_input":"Name this shape.","answer":"circle"}
```

A builder takes `(record, params)` and returns inference request fields.
A scorer takes `(prediction, record, params)` and returns a finite number
in the closed interval from zero to one, or a mapping containing that number
under `score`. The following minimal scorer illustrates the evaluation
interface. Keep it in your own importable `my_tasks.py`.

```python
def score(prediction, record, params):
    return float(prediction.strip().casefold() == record["answer"].strip().casefold())
```

Set `evaluation.batch_size`, `evaluation.engine.tensor_parallel_size`,
`evaluation.engine.max_model_len` and `evaluation.generation.max_tokens`.
The backend accepts `vllm` or `transformers_eager`. Some model adapters
require eager inference. For tensor-parallel inference, use device groups of
equal size with compatible model dimensions. Standalone evaluation needs
`seed`, `runtime`, `output_dir` and only the requested task group.

```bash
python -m recipe_sandbox.autoselection_vl validate \
  --for-command evaluate --config "$WORK/run.yaml" \
  --checkpoint "$CHECKPOINT" --role main
python -m recipe_sandbox.autoselection_vl evaluate \
  --config "$WORK/run.yaml" --checkpoint "$CHECKPOINT" --role main
```

Use `--role ood` for an independent OOD evaluation. Each task score is the
mean over its examples. The group score gives each task equal weight,
regardless of task size.

## SAE

A sparse autoencoder (SAE) encodes activations from a chosen layer.
Search accepts a compatible encoder directory with `artifact.json`,
`cfg.json` and `sae.safetensors`. To train your own, fill in
[sae.yaml](configs/sae.yaml) and use a separate pair of new output directories.

| Section | What to provide |
| --- | --- |
| Input | `source_json`, `image_root`, `seed` and `validation_size`. Choose `all_records` or `train_sample_size`. |
| Encoding | `include_answers`, `attn_implementation`, `max_length`, `max_pixels` and `max_dynamic_patch`. Set `include_answers` to true for search. |
| Architecture | `sae.expansion_factor`, `sae.k` and a nonempty `tasks` list. Each task has `name`, `adapter`, `model_path` and an integer `layer_index`. |
| Training | `token_batch_size`, `buffer_tokens`, `learning_rate`, `warmup_ratio`, `max_grad_norm` and `eval_every`. Choose either `max_epochs` or `max_steps`. |
| Runtime | `runtime.device_type` set to `npu` and a list of `runtime.devices`. Use separate `output_root` and `model_output_root` paths. |

The SAE reader accepts a JSON array of single-image conversations.
Paths are relative to `image_root`. Alternate `human` and `gpt` turns,
with one image marker in the first turn. Supply enough distinct images to
keep the training and validation partitions separate.

```json
[
  {
    "id": "shape-activation",
    "image": "shape.png",
    "conversations": [
      {"from": "human", "value": "<image> Describe the outline."},
      {"from": "gpt", "value": "It has straight edges."}
    ]
  }
]
```

```bash
python -m recipe_sandbox.autoselection_vl validate \
  --for-command sae --config "$WORK/sae.yaml"
python -m recipe_sandbox.autoselection_vl sae --config "$WORK/sae.yaml"
```

The trainer exports the best validation encoder under
`model_output_root/<task-name>`. Point `scoring.sae_path` to that directory.
Match the encoder to the model family, activation layer and input policy.

### Model adapters

| Model family | SAE adapter |
| --- | --- |
| Qwen2.5-VL | `qwen2_5_vl` |
| Qwen3.5 | `qwen3_5` |
| InternVL2.5 | `internvl2_5` |
| LLaVA with a Phi template | `llava` |
| Gemma 3 | `gemma3` |
| Phi Vision | `phi3_v` |

These are dispatch identifiers. Check the model class, processor and
accelerator support in your environment. Qwen3.5 requires a Transformers
build with `Qwen3_5ForConditionalGeneration`. The Gemma embedding plugin
targets Transformers 4.57.6 with ZeRO-3. A single dependency combination
has not been verified across all adapters.

## Search

### How a candidate is chosen

1. Compute features on the input pool. Exclude overlength records and
   freeze the remaining pool. Static percentile ranks stay fixed across
   filter steps. Ties share a midpoint rank.
2. Generate initial recipes with the upstream warmup sampler. Train and
   evaluate each candidate on Main. The warmup evaluations count toward
   the same search budget.
3. Fit a Gaussian process to completed observations. The agent inspects
   distributions, proposes recipes and chooses a distinct eligible selection.
   It may revise the explanation shown for a past observation by citing a
   completed evaluation. Raw observations and past decisions stay unchanged.
4. Train the chosen selection from the common base model. Filter historical
   loss or reward using observations from the parent recipe. Samples without
   observations remain eligible.
5. Select the highest measured Main score across completed candidates.
   The earliest completion wins a tie. If OOD tasks are configured, evaluate
   only the winner on that group.

### Search settings

Fill in the training and Main evaluation sections first. Then configure the
following fields in [run.yaml](configs/run.yaml).

| Section | Settings |
| --- | --- |
| `scoring` | Supply `sae_path`, `sample_top_k`, `sae_token_batch_size` and `varentropy_token_chunk_size`. Optional `sae_max_length` caps the encoder input. A specific `device` must belong to the runtime device list. |
| `operators` | Select unique operator names. Include `historical_loss_filter` for SFT or `historical_reward_filter` for GRPO. |
| `search` | Set `max_evaluations`, `n_lhs_seeds`, `min_viable_samples`, `stagnation_patience` and `k_exploration`. Warmup count cannot exceed the budget. |
| `search.agent` | Set `proposals_per_round` and the `tool_limits` entries `inspect_recipe` and `inspect_distribution`. The recipe inspection limit must cover the proposal count. |
| `llm` | Supply `model`, `base_url`, `api_key_env`, `max_attempts` and `timeout_seconds` for a chat endpoint that supports tool calls. |

Warmup needs at least two operators drawn from `truncate_samples`,
`mona_filter`, `ifd_filter` and `varentropy_filter`. MONA requires a
separate `prototype` file for every Main task. Prototypes contain `id`,
`images` and `text_input`. OOD tasks cannot define prototypes.

The agent can also use `union` to include a previously evaluated selection
or `semdedup` to remove near duplicates. For the latter, set
`search.agent.semdedup_clusters`, `cache_bytes` and `similarity_block_size`.
A candidate that drops below `min_viable_samples` is invalid.

Set `llm.api_key_env` to the **name** of an environment variable and provide
its value outside the configuration. The agent sends task names, recipe
descriptions, summary statistics and evaluation history to the configured
endpoint. Choose a service suitable for that information.

```bash
python -m recipe_sandbox.autoselection_vl validate --config "$WORK/run.yaml"
python -m recipe_sandbox.autoselection_vl search --config "$WORK/run.yaml"
```

## Outputs

| Path under the run directory | Contents |
| --- | --- |
| `metrics/rejected.json` | Records excluded during feature computation |
| `recipes/` | Selected IDs, execution traces and recipe manifests |
| `candidates/<name>/` | Selected records, training logs, model and Main evaluation |
| `history.json` | Completed recipes and measured scores in execution order |
| `reports.json` | Original agent reports and the revised view after agent rounds |
| `budget.json` | Requested and completed evaluation counts |
| `best.json` | Winning recipe name, Main score and checkpoint path |
| `ood/` | Optional final evaluation |

Task scores in `summary.json` and the mean in `aggregate.json` use the
unit interval. The search history and winner use percentages for the overall
Main score. Each run starts fresh. If a job stops early, inspect the logs
and budget before starting a new run in a different directory.

### Local checks

Run the repository tests and the module tests from the root with `src` on
`PYTHONPATH`. The checks use synthetic examples and simulated training and
evaluation. They do not establish model quality or accelerator compatibility.

```bash
python -m pip install pytest
python -m pytest -q tests src/recipe_sandbox/autoselection_vl/tests
```
