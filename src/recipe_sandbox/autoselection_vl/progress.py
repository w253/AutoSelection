from contextlib import contextmanager

from .display_paths import relative_text


def message(stage, text):
    print(f"[{stage}] {text}", flush=True)


class Progress:
    def __init__(self, stage, total, unit="", initial=0):
        self.stage, self.total, self.unit, self.current = stage, total, unit, initial

    def update(self, current, detail=""):
        if current != self.current or detail:
            self.current = current
            message(self.stage, f"{current}/{self.total} {self.unit} {detail}")


@contextmanager
def relay_training_progress(path):
    message("Training", relative_text(path))
    yield
