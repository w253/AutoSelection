from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator, Sequence


def _group_has_live_members(group_id: int) -> bool:
    if os.path.isdir("/proc"):
        for name in os.listdir("/proc"):
            if not name.isdecimal():
                continue
            try:
                with open("/proc/" + name + "/stat", encoding="utf-8") as stream:
                    fields = stream.read().rsplit(")", 1)[1].split()
            except (FileNotFoundError, ProcessLookupError):
                continue
            if int(fields[2]) == group_id and fields[0] not in {"Z", "X"}:
                return True
        return False
    try:
        os.killpg(group_id, 0)
        return True
    except ProcessLookupError:
        return False


def _stop_process(process: subprocess.Popen, grace_seconds: float = 10.0) -> None:
    if os.name == "posix":

        def signal_group(sig: int) -> bool:
            try:
                os.killpg(process.pid, sig)
                return True
            except ProcessLookupError:
                return False

        alive = signal_group(signal.SIGTERM)
        deadline = time.monotonic() + grace_seconds
        while alive and time.monotonic() < deadline:
            process.poll()
            alive = _group_has_live_members(process.pid)
            if alive:
                time.sleep(0.1)
        if alive:
            signal_group(signal.SIGKILL)
            deadline = time.monotonic() + grace_seconds
            while _group_has_live_members(process.pid):
                process.poll()
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"Process group {process.pid} is still active")
                time.sleep(0.1)
    elif process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=grace_seconds)
        except subprocess.TimeoutExpired:
            process.kill()
    process.wait(timeout=grace_seconds)


@contextmanager
def managed_process(command: Sequence[str], **kwargs: Any) -> Iterator[subprocess.Popen]:
    """Clean up the child process group on interruption."""
    if kwargs.get("stdout") == subprocess.PIPE or kwargs.get("stderr") == subprocess.PIPE:
        raise ValueError("Use a log file or inherit standard output")
    previous = None
    process = None
    primary = None
    main_thread = threading.current_thread() is threading.main_thread()

    def interrupted(signum: int, frame: Any) -> None:
        raise SystemExit(128 + signum)

    if main_thread:
        previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        process = subprocess.Popen(command, start_new_session=os.name == "posix", **kwargs)
        yield process
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            if main_thread:
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
            if process is not None:
                try:
                    _stop_process(process)
                except BaseException as error:
                    if primary is None:
                        raise
                    message = "Child process cleanup failed: " + repr(error)
                    if hasattr(primary, "add_note"):
                        primary.add_note(message)
                    try:
                        print(message, file=sys.stderr, flush=True)
                    except Exception:
                        pass
        finally:
            if main_thread:
                signal.signal(signal.SIGTERM, previous)


def run_managed_process(command: Sequence[str], **kwargs: Any) -> None:
    with managed_process(command, **kwargs) as process:
        code = process.wait()
        if code:
            raise subprocess.CalledProcessError(code, command)
