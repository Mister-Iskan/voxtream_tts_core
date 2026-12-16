import argparse
import json
import os
import sys
from collections.abc import Callable, Iterator
from contextlib import closing, suppress
from functools import partial
from pathlib import Path
from queue import Full, Queue
from threading import Event, Lock, Thread
from typing import TextIO

from . import const
from .dto.commands import Command, ControlCommand, SkipCommand
from .dto.requests import SpeechRequest
from .imports import import_optional
from .runtime import SpeechRuntime
from .synthesis.voxtream import VoXtreamEngine, prepare_assets

_protocol = import_optional(".protocol", package=__package__, allow_missing="pydantic")


def _command_handlers(runtime: SpeechRuntime) -> dict[type[Command], Callable[..., None]]:
    control_handlers = {
        "cancel": runtime.cancel,
        "consumed": runtime.consumed,
    }

    def skip(command: SkipCommand) -> None:
        runtime.skip(command.request_id, command.group_index)

    def control(command: ControlCommand) -> None:
        control_handlers[command.action](command.request_id)

    return {
        SpeechRequest: runtime.submit,
        SkipCommand: skip,
        ControlCommand: control,
    }


class BridgeInput:
    """Wake a blocked command consumer when the output pipe disappears."""

    def __init__(self) -> None:
        self.failed = Event()
        self._lines: Queue[bytes] = Queue(maxsize=1)

    def disconnect(self) -> None:
        self.failed.set()
        with suppress(Full):
            self._lines.put_nowait(b"")

    def _read(self) -> None:
        with os.fdopen(os.dup(sys.stdin.fileno()), "rb") as source:
            try:
                for line in iter(lambda: source.readline(const.MAX_INPUT_BYTES + 1), b""):
                    if self.failed.is_set():
                        return
                    self._lines.put(line)
            except OSError:
                self.disconnect()
                return
            self._lines.put(b"")

    def lines(self) -> Iterator[bytes]:
        Thread(target=self._read, name="tts-stdin", daemon=True).start()
        for line in iter(self._lines.get, b""):
            if self.failed.is_set():
                return
            yield line


class BridgeOutput:
    def __init__(self, stream: TextIO, disconnect: Callable[[], None]) -> None:
        self._stream = stream
        self._disconnect = disconnect
        self._lock = Lock()

    def emit(self, event: dict[str, object]) -> None:
        line = json.dumps(event, ensure_ascii=True, separators=(",", ":")) + "\n"
        try:
            with self._lock:
                self._stream.write(line)
        except (BrokenPipeError, ConnectionResetError):
            self._disconnect()
            raise


def _run_commands(reader: BridgeInput, handlers) -> int:
    if _protocol is None:
        raise ModuleNotFoundError("Pydantic is required to process JSONL commands.", name="pydantic")

    for line in reader.lines():
        if len(line) > const.MAX_INPUT_BYTES:
            return 2
        try:
            command = _protocol.parse_command(line)
        except (TypeError, ValueError, RecursionError):
            return 2
        try:
            handlers[type(command)](command)
        except (BrokenPipeError, ConnectionResetError):
            return 1
    return int(reader.failed.is_set())


def run_bridge(voices_dir: Path = const.DEFAULT_VOICES_DIR) -> int:
    output_fd = os.dup(sys.stdout.fileno())
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    reader = BridgeInput()
    create_engine = partial(VoXtreamEngine, voices_dir=voices_dir)
    with (
        os.fdopen(output_fd, "w", encoding="utf-8", newline="\n", buffering=1) as output,
        closing(SpeechRuntime(BridgeOutput(output, reader.disconnect).emit, create_engine)) as runtime,
    ):
        return _run_commands(reader, _command_handlers(runtime))


def main() -> int:
    parser = argparse.ArgumentParser(description="Local VoXtream3 synthesis over stdin and stdout.")
    parser.add_argument("--prepare", action="store_true", help="Download model resources and verify synthesis.")
    parser.add_argument(
        "--language", action="append", choices=sorted(const.LANGUAGES), metavar="CODE",
        help="Language to verify with --prepare. Repeat for multiple languages. Defaults to all supported languages.",
    )
    parser.add_argument("--voices-dir", type=Path, default=const.DEFAULT_VOICES_DIR,
                        help="Directory for custom MP3 voices (default: ~/.tts-core/voices).")
    args = parser.parse_args()
    if not (3, 12) <= sys.version_info[:2] < (3, 14):
        print("VoXtream3 requires Python 3.12 or 3.13.", file=sys.stderr)
        return 2
    if args.language and not args.prepare:
        parser.error("--language requires --prepare")
    if args.prepare:
        languages = prepare_assets(voices_dir=args.voices_dir, languages=args.language)
        print(f"VoXtream3 is ready. Verified languages: {', '.join(languages)}.")
        return 0
    return run_bridge(args.voices_dir)
