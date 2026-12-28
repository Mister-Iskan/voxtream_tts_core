import json
import os
import subprocess
import sys
from base64 import b64decode
from contextlib import contextmanager
from pathlib import Path
from queue import Queue
from threading import Thread
from unittest import TestCase

import tts_core

ROOT = Path(__file__).resolve().parents[1]
FAKE_WORKER = """
from tts_core import runner, runtime

class FixtureEngine:
    sample_rate = 24000

    def __init__(self):
        print("fixture diagnostics", flush=True)

    def iter_pcm(self, text, language, voice, cancel, *, speaking_rate):
        for _ in range(18):
            yield b"\\x02\\x01" * 1920

runtime.create_voxtream_wrapper = lambda *, voices_dir, language: FixtureEngine()
raise SystemExit(runner.run_bridge())
"""


def read_output(stream, lines: Queue) -> None:
    try:
        for line in stream:
            lines.put(line)
    finally:
        lines.put(None)


def send(process, message: dict) -> None:
    process.stdin.write(json.dumps(message) + "\n")
    process.stdin.flush()


@contextmanager
def fixture_process(worker=FAKE_WORKER):
    with subprocess.Popen(
        [sys.executable, "-u", "-c", worker], cwd=ROOT,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8",
    ) as process:
        lines = Queue()
        reader = Thread(target=read_output, args=(process.stdout, lines), daemon=True)
        reader.start()
        try:
            yield process, lines
        finally:
            if process.poll() is None:
                process.kill()
            reader.join(timeout=5)


class StdioContractTests(TestCase):
    def test_cli_help_needs_no_model_dependencies(self):
        result = subprocess.run(
            [sys.executable, "-S", "-m", "tts_core", "--help"],
            cwd=ROOT, capture_output=True, timeout=5, check=True,
            env={**os.environ, "PYTHONPATH": str(Path(tts_core.__file__).resolve().parents[1])},
        )
        self.assertIn(b"--prepare", result.stdout)
        self.assertEqual(result.stderr, b"")

    def test_cli_rejects_malformed_input_without_a_model(self):
        invalid = (
            b"{not json}", b"[]", b'{"action":"speak","id":"a","params":null}',
        )
        for line in invalid:
            with self.subTest(line=line):
                result = subprocess.run(
                    [sys.executable, "-m", "tts_core"], input=line + b"\n",
                    cwd=ROOT, capture_output=True, timeout=5, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, b"")

    def test_cli_rejects_removed_text_input_commands(self):
        for action in ("speak_start", "speak_text", "speak_end"):
            with self.subTest(action=action):
                line = json.dumps({"action": action, "id": "test", "text": "Text"}).encode()
                result = subprocess.run(
                    [sys.executable, "-m", "tts_core"], input=line + b"\n",
                    cwd=ROOT, capture_output=True, timeout=5, check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, b"")

    def test_pcm_stream_acknowledgements_and_diagnostics(self):
        with fixture_process() as (process, lines):
            send(process, {"action": "speak", "id": "test", "params": {
                "text": "Тест.", "language": "ru", "voice": "male", "cleanup": False,
            }})
            first = lines.get(timeout=5)
            self.assertEqual(json.loads(first), {"id": "test", "event": "started", "totalSentences": 1})
            packets = []
            while True:
                event = json.loads(lines.get(timeout=5))
                self.assertEqual(event["id"], "test")
                if event["event"] == "completed":
                    break
                self.assertEqual(event["event"], "audio")
                self.assertEqual(event["mimeType"], "audio/pcm")
                self.assertEqual((event["sampleRate"], event["channels"], event["sampleFormat"]), (24000, 1, "s16le"))
                self.assertEqual(event["sentenceIndex"], 0)
                packets.append(b64decode(event["audioBase64"], validate=True))
                send(process, {"action": "consumed", "id": "test"})
            self.assertGreater(len(packets), 3)
            self.assertEqual(b"".join(packets), b"\x02\x01" * 1920 * 18)
            process.stdin.close()
            self.assertEqual(process.wait(timeout=5), 0)
            self.assertEqual(process.stderr.read().strip(), "fixture diagnostics")

    def test_synthesis_subprocess_cannot_read_bridge_commands(self):
        worker = """
import subprocess
import sys
from tts_core import runner, runtime

class FixtureEngine:
    sample_rate = 24000

    def __init__(self):
        result = subprocess.run(
            [sys.executable, "-S", "-c", "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read(1))"],
            capture_output=True, timeout=2, check=True,
        )
        assert not result.stdout

    def iter_pcm(self, *args, **kwargs):
        yield bytes(480)

runtime.create_voxtream_wrapper = lambda **kwargs: FixtureEngine()
raise SystemExit(runner.run_bridge())
"""
        with fixture_process(worker) as (process, lines):
            for request_id in ("first", "next"):
                send(process, {"action": "speak", "id": request_id, "params": {
                    "text": "Test.", "language": "en", "voice": "male", "cleanup": False,
                }})
                for expected in ("started", "audio", "completed"):
                    event = json.loads(lines.get(timeout=5))
                    self.assertEqual((event["id"], event["event"]), (request_id, expected))
            process.stdin.close()
            self.assertEqual(process.wait(timeout=5), 0)

    def test_disconnect_exits_even_when_stdin_is_still_open(self):
        with subprocess.Popen(
            [sys.executable, "-u", "-c", FAKE_WORKER], cwd=ROOT, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
        ) as process:
            try:
                process.stdout.close()
                send(process, {"action": "speak", "id": "test", "params": {
                    "language": "en", "voice": "male", "text": "Test.", "cleanup": False,
                }})
                self.assertNotEqual(process.wait(timeout=4), 0)
            finally:
                process.kill()

    def test_control_commands_are_processed_while_pcm_is_blocked(self):
        with fixture_process() as (process, lines):
            params = {"text": "Test.", "language": "en", "voice": "male", "cleanup": False}
            for request_id in ("skip", "cancel", "next"):
                send(process, {"action": "speak", "id": request_id, "params": params})
                first = json.loads(lines.get(timeout=5))
                self.assertEqual((first["id"], first["event"]), (request_id, "started"))
                for _ in range(3):
                    self.assertEqual(json.loads(lines.get(timeout=5))["event"], "audio")
                if request_id == "skip":
                    send(process, {"action": "skip", "id": request_id, "sentenceIndex": 0})
                    self.assertEqual(json.loads(lines.get(timeout=5)), {"id": request_id, "event": "completed"})
                elif request_id == "cancel":
                    send(process, {"action": "cancel", "id": request_id})
            process.stdin.close()
            self.assertEqual(process.wait(timeout=5), 0)
