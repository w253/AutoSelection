import argparse
import json

from .config import load_yaml, new_output, repository_path


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m recipe_sandbox.autoselection_vl",
        description="AutoSelection-VL. Search multimodal recipes or run a single training or evaluation stage.",
    )
    parser.add_argument("command", choices=["validate", "search", "train", "evaluate", "sae"])
    parser.add_argument("--config", required=True, help="YAML path relative to the repository root")
    parser.add_argument(
        "--for-command",
        choices=["search", "train", "evaluate", "sae"],
        dest="target",
        help="Validation target (default: search)",
    )
    parser.add_argument("--checkpoint", help="Model directory for standalone evaluation")
    parser.add_argument("--role", choices=["main", "ood"])
    args = parser.parse_args(argv)
    check = args.command == "validate"
    if args.target and not check:
        parser.error("--for-command requires validate")
    cmd = (args.target or "search") if check else args.command
    if cmd != "evaluate" and (args.role or args.checkpoint):
        parser.error("Only evaluate accepts a checkpoint and role")
    try:
        if cmd == "sae":
            from .sae.launcher import run_training, validate_config

            if check:
                validate_config(load_yaml(args.config))
            else:
                return run_training(args.config)
        else:
            from .search import load_run, run

            if cmd == "evaluate":
                if not args.role or not args.checkpoint:
                    parser.error("Provide --checkpoint and --role")
                model = repository_path(args.checkpoint)
                if not (model / "config.json").is_file():
                    raise ValueError("Missing checkpoint configuration")
            cfg, training, main_tasks, ood = load_run(args.config, cmd, args.role)
            if cmd != "evaluate":
                from .data.pool import FixedPool
                from .training.data import training_record

                pool = FixedPool.from_config(cfg["data"])
                for row in pool.records.values():
                    training_record(row, cfg["mode"])
                    if cmd == "search":
                        from .scoring.metric_inputs import training_metric_conversation

                        training_metric_conversation(row)
            if not check:
                if cmd == "search":
                    print(json.dumps(run(cfg, training, pool, main_tasks, ood)))
                elif cmd == "train":
                    from .training.runner import train

                    root = new_output(cfg["output_dir"])
                    dataset = pool.materialize(pool.records, root / "input.jsonl")
                    print(
                        train(
                            cfg["mode"],
                            training,
                            cfg["runtime"],
                            dataset,
                            root / "model",
                            root / "train.log",
                        )
                    )
                else:
                    from .evaluation.run import evaluate

                    print(
                        evaluate(
                            model,
                            main_tasks or ood,
                            cfg["evaluation"],
                            cfg["runtime"],
                            new_output(cfg["output_dir"]),
                        )
                    )
        if check:
            print(
                "Configuration and inputs validated. Hardware and external services were not tested."
            )
    except (ValueError, KeyError, TypeError, OSError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
