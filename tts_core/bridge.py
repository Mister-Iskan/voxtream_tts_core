import json
import logging
from threading import Condition, Lock
from typing import BinaryIO, TextIO

from . import const
from .protocol import COMMAND_ADAPTER, Command


class CommandQueue:
    """One pending command. EOF drains it; a broken pipe discards it."""

    def __init__(self) -> None:
        self._ready = Condition()
        self._pending: Command | None = None
        self._closed = False

    def put(self, command: Command) -> bool:
        with self._ready:
            self._ready.wait_for(lambda: self._pending is None or self._closed)
            if self._closed:
                return False
            self._pending = command
            self._ready.notify_all()
            return True

    def get(self) -> Command | None:
        with self._ready:
            self._ready.wait_for(lambda: self._pending is not None or self._closed)
            command, self._pending = self._pending, None
            self._ready.notify_all()
            return command

    def close(self, *, discard: bool = False) -> None:
        with self._ready:
            self._closed = True
            if discard:
                self._pending = None
            self._ready.notify_all()


class Bridge:
    def __init__(self, queue: CommandQueue, output: TextIO) -> None:
        self.queue = queue
        self._output = output
        self._lock = Lock()
        self.exit_code = 0

    @staticmethod
    def parse_command(line: bytes) -> Command:
        if len(line) > const.MAX_INPUT_BYTES:
            raise ValueError("Command exceeds the input limit.")
        return COMMAND_ADAPTER.validate_json(line)

    def dispatch(self, line: bytes) -> bool:
        return self.queue.put(self.parse_command(line))

    def read(self, source: BinaryIO) -> None:
        try:
            with source:
                while line := source.readline(const.MAX_INPUT_BYTES + 1):
                    if not self.dispatch(line):
                        return
        except (ValueError, RecursionError):
            logging.getLogger(__name__).error("Invalid JSONL command.")
            self.exit_code = 2
        except OSError:
            self._disconnect()
        finally:
            self.queue.close()

    def emit(self, event: dict[str, object]) -> None:
        line = json.dumps(event, ensure_ascii=True, separators=(",", ":")) + "\n"
        try:
            with self._lock:
                self._output.write(line)
                self._output.flush()
        except OSError:
            self._disconnect()
            raise

    def _disconnect(self) -> None:
        self.exit_code = 1
        self.queue.close(discard=True)
