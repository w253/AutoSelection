from recipe_sandbox.autoselection_vl.progress import Progress, message
from swift.callbacks import callbacks_map
from transformers import TrainerCallback


class VLProgressCallback(TrainerCallback):

    def __init__(self, trainer):
        self.progress = None
        self.epochs = None

    def on_train_begin(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            self.epochs = getattr(args, "num_train_epochs", None)
            self.progress = Progress(
                "Train", state.max_steps, unit="optimizer steps", initial=state.global_step
            )
            message("Train", f"Starting | output={args.output_dir} | steps={state.max_steps}")
            self.progress.update(state.global_step)

    def on_step_end(self, args, state, control, **kwargs):
        if self.progress is not None:
            detail = f"epoch={state.epoch:.2f}" if state.epoch is not None else ""
            if detail and self.epochs is not None:
                detail += f"/{self.epochs:g}"
            self.progress.update(state.global_step, detail)

    def on_train_end(self, args, state, control, **kwargs):
        if self.progress is not None:
            message(
                "Train",
                f"Training complete | steps={state.global_step}/{state.max_steps} | saving model",
            )


callbacks_map["autoselection_vl_progress"] = VLProgressCallback
