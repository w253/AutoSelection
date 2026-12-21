from pathlib import Path

from .config import REPOSITORY_ROOT


def relative_text(path):
    path = Path(path).resolve()
    return str(path.relative_to(REPOSITORY_ROOT) if path.is_relative_to(REPOSITORY_ROOT) else path)
