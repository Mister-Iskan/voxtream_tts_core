import os
import sys
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import NamedTuple


class Profile(NamedTuple):
    torch: int
    llama: int


def cpu_profile(platform: str, cores: int) -> tuple[int, int]:
    if platform == "win32":
        return min(4, max(1, cores - 1)), 1
    return min(4, cores), 2


def candidates(threads: int) -> list[Profile]:
    half = max(1, threads // 2)
    return list(dict.fromkeys([
        Profile(threads, threads), Profile(half, threads), Profile(1, threads), Profile(half, half),
    ]))


def cache_file(cores: int) -> Path | None:
    directory = os.getenv("VOXTREAM_PROMPT_CACHE")
    if not directory:
        return None
    root = Path(directory)
    if not root.is_absolute() or root.is_symlink() or root.is_junction():
        return None
    return root / f"cpu-v1-{sys.platform}-{cores}.bin"


def read_profile(path: Path | None, choices: list[Profile]) -> Profile | None:
    if path is None or path.is_symlink() or not path.is_file():
        return None
    try:
        with path.open("rb") as source:
            data = source.read(32)
        return next((profile for profile in choices if data == bytes(profile)), None)
    except OSError:
        return None


def save_profile(path: Path | None, profile: Profile) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as output:
            output.write(bytes(profile))
            output.close()
            os.replace(output.name, path)
    except OSError:
        pass


class CpuTuner:
    """Compare steady frame times without counting playback waits or synthesizing extra speech."""

    def __init__(self, threads: int, cores: int, apply, *, enabled: bool) -> None:
        self._choices = candidates(threads)
        self._path = cache_file(cores) if enabled else None
        self._apply = apply
        cached = read_profile(self._path, self._choices)
        self.profile = cached or self._choices[0]
        self.tuning = enabled and cached is None and len(self._choices) > 1
        self._times = []
        self._scores = {}
        self._warmup = 4
        if cached and cached != self._choices[0]:
            apply(cached)

    def observe(self, seconds: float) -> None:
        if not self.tuning:
            return
        if self._warmup:
            self._warmup -= 1
            return
        self._times.append(seconds)
        if len(self._times) < 12:
            return
        self._scores[self.profile] = median(self._times)
        self._times.clear()
        baseline = self._choices[0]
        if self._scores[baseline] < 0.055:
            self.tuning = False
            save_profile(self._path, baseline)
            return
        if len(self._scores) < len(self._choices):
            selected = self._choices[len(self._scores)]
            self._warmup = 2
        else:
            selected = min(self._scores, key=self._scores.get)
            if self._scores[selected] > self._scores[baseline] * 0.93:
                selected = baseline
            self.tuning = False
            save_profile(self._path, selected)
        if selected != self.profile:
            self._apply(selected)
            self.profile = selected

    def frames(self, stream, cancel):
        iterator = iter(stream)
        first = True
        while self.tuning and not cancel.is_set():
            start = perf_counter()
            frame = next(iterator, None)
            if frame is None:
                return
            elapsed = perf_counter() - start
            if not first and not cancel.is_set():
                self.observe(elapsed)
            first = False
            yield frame
        if not cancel.is_set():
            yield from iterator
