import os
from pathlib import Path
from queue import Empty, Queue
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import Mock

from tts_core.protocol import parse_command
from tts_core.runner import _run_commands
from tts_core.synthesis.voice_sample import VoiceSample

from tts_core import (
    SpeechRequest,
    SpeechRuntime,
    SynthesisError,
    VoXtreamEngine,
)


class IteratorEngine:
    sample_rate = 24_000

    def iter_pcm(self, *args, **kwargs):
        return iter((bytes(10),))


def selection(name: str) -> SpeechRequest:
    return SpeechRequest(name, "A phrase.", "en", "male", False)


class LifecycleTests(TestCase):
    def test_optional_iterator_close_and_skip_before_started(self):
        events = Queue()
        runtime = SpeechRuntime(events.put, IteratorEngine)
        self.addCleanup(runtime.close)
        with runtime._condition:
            runtime.submit(selection("skip"))
            runtime.skip("skip", 0)
        self.assertEqual([events.get(timeout=1)["event"] for _ in range(2)], ["started", "completed"])
        runtime.submit(selection("next"))
        self.assertEqual([events.get(timeout=1)["event"] for _ in range(3)], ["started", "audio", "completed"])

    def test_receiver_failures_never_strand_next_request(self):
        class FailedEngine(IteratorEngine):
            def iter_pcm(self, text, *args, **kwargs):
                if text == "fail":
                    raise SynthesisError("fixture")
                return super().iter_pcm()

        for target in ("started", "audio", "completed", "error"):
            with self.subTest(target=target):
                failed, output = Event(), Queue()

                def emit(event, target=target, failed=failed, output=output):
                    if event["id"] == "bad" and event["event"] == target:
                        failed.set()
                        raise ValueError("private message")
                    if event["id"] == "good":
                        output.put(event["event"])

                runtime = SpeechRuntime(emit, FailedEngine)
                try:
                    with self.assertLogs("tts_core.runtime", level="WARNING") as logs:
                        runtime.submit(selection("bad")._replace(text="fail" if target == "error" else "ok"))
                        self.assertTrue(failed.wait(2))
                        runtime.submit(selection("good"))
                        self.assertEqual([output.get(timeout=2) for _ in range(3)], ["started", "audio", "completed"])
                    self.assertNotIn("private message", str(logs.output))
                finally:
                    runtime.close()

    def test_stop_and_timeout_are_observable(self):
        started, release, output = Event(), Event(), Queue()

        def engine():
            started.set()
            release.wait(2)
            return IteratorEngine()

        runtime = SpeechRuntime(output.put, engine)
        runtime.submit(selection("one"))
        self.assertTrue(started.wait(1))
        self.assertFalse(runtime.close(timeout=0))
        release.set()
        self.assertTrue(runtime.close())
        self.assertEqual(output.get(timeout=1)["event"], "started")
        with self.assertRaises(Empty):
            output.get_nowait()
        with self.assertRaises(RuntimeError):
            runtime.submit(selection("two"))

    def test_handler_value_error_is_internal_and_wire_requires_utf8(self):
        raw = '{"action":"cancel","id":"one"}'
        with self.assertRaises(UnicodeError):
            parse_command(raw.encode("utf-16"))
        with self.assertRaises(ValueError):
            _run_commands(Mock(lines=lambda: iter([raw.encode()])), {type(parse_command(raw.encode())): Mock(side_effect=ValueError)})

    def test_stop_during_engine_start_allows_next_request(self):
        started, release, output = Event(), Event(), Queue()

        def engine():
            started.set()
            if not release.wait(5):
                raise RuntimeError("Engine fixture was not released.")
            return IteratorEngine()

        runtime = SpeechRuntime(output.put, engine)
        try:
            runtime.submit(selection("old"))
            self.assertTrue(started.wait(2))
            self.assertEqual(output.get(timeout=2), {"id": "old", "event": "started", "totalSentences": 1})
            runtime.cancel("old")
            runtime.submit(selection("next"))
            release.set()
            events = [output.get(timeout=2) for _ in range(3)]
            self.assertEqual(
                [(event["id"], event["event"]) for event in events],
                [("next", "started"), ("next", "audio"), ("next", "completed")],
            )
        finally:
            release.set()
            runtime.close()

    def test_voice_read_rejects_changes_to_open_file(self):
        with TemporaryDirectory() as root:
            directory = Path(root)
            path = directory / "voice.mp3"
            path.write_bytes(b"first")
            with VoiceSample(directory, path.name).open() as (fingerprint, source):
                path.write_bytes(b"longer")
                with self.assertRaisesRegex(SynthesisError, "voice sample changed"):
                    VoiceSample.read_verified(source, fingerprint)

    def test_voice_replacement_between_validation_and_encoding(self):
        with TemporaryDirectory() as root:
            directory = Path(root)
            path = directory / "voice.mp3"
            path.write_bytes(b"first")
            engine = VoXtreamEngine.__new__(VoXtreamEngine)
            engine._voices_dir = directory
            engine._prompt_key = engine._prompt_encoding = None
            engine._backend = Mock(voices={})
            snapshots = []

            def validate(snapshot):
                snapshots.append(snapshot)
                replacement = directory / "replacement"
                replacement.write_bytes(b"second")
                os.replace(replacement, path)

            engine._backend.validate_mp3.side_effect = validate
            engine._backend.encode_prompt.side_effect = Path.read_bytes
            self.assertEqual(engine._prompt("voice.mp3")[1], b"first")
            self.assertFalse(snapshots[0].exists())
            self.assertEqual(engine._prompt("voice.mp3")[1], b"second")
            path.unlink()
            path.symlink_to(snapshots[0])
            with self.assertRaises(SynthesisError):
                engine._prompt("voice.mp3")
