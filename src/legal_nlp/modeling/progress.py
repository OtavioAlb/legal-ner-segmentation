"""Optional, terminal-only progress bars; structured JSON stays on stdout."""
from __future__ import annotations

import sys
from contextlib import contextmanager
from typing import Any, TextIO


class _NullBar:
    def update(self, n: int = 1) -> None:
        pass

    def set_description_str(self, description: str, *, refresh: bool = True) -> None:
        pass

    def set_postfix(self, ordered_dict=None, refresh: bool = True, **kwargs) -> None:
        pass


class ProgressReporter:
    """Use tqdm on stderr, or a no-op in noninteractive/disabled runs.

    Forced progress is opt-in and fails explicitly if tqdm is not installed.
    Automatic mode does not add a required dependency to offline tests,
    noninteractive jobs or callers of the modeling API.
    """
    def __init__(self, mode: str = "auto", stream: TextIO | None = None):
        if mode not in {"auto", "on", "off"}:
            raise ValueError("Progress mode must be auto, on or off")
        self.stream = stream if stream is not None else sys.stderr
        self.factory: Any = None
        if mode == "off" or (mode == "auto" and not self.stream.isatty()):
            return
        try:
            from tqdm import tqdm
        except ImportError as exc:
            if mode == "on":
                raise RuntimeError(
                    'Install tqdm or use --progress off; pip install -e ".[training-progress]"'
                ) from exc
            return
        self.factory = tqdm

    @property
    def enabled(self) -> bool:
        return self.factory is not None

    @contextmanager
    def bar(self, *, total: int, desc: str, unit: str):
        if self.factory is None:
            yield _NullBar()
            return
        with self.factory(total=total, desc=desc, unit=unit, file=self.stream,
                          dynamic_ncols=True, mininterval=.5, leave=True) as bar:
            yield bar

    def write(self, message: str) -> None:
        # tqdm.write temporarily clears a live progress bar. The event itself
        # is always written to stdout so redirected JSON remains parseable.
        if self.factory is None:
            print(message, flush=True)
        else:
            self.factory.write(message, file=sys.stdout)
            sys.stdout.flush()
