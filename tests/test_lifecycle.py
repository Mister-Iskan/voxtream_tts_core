import json
from pathlib import Path
from queue import Empty, Queue
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import Mock

from tts_core.bridge import Bridge
from tts_core.protocol import SpeakCommand, SpeakParams
from tts_core.runtime import VoXtreamAPI
from tts_core.synthesis import SynthesisError
from tts_core.synthesis.voice_sample import VoiceSample


class IteratorEngine:
    sample_rate = 24_000

    def iter_pcm(self, *args, **kwargs):
        yield bytes(10)


def selection(name: str, text: str = "A phrase.") -> SpeakCommand:
    return SpeakCommand(id=name, params=SpeakParams(text=text, language="en", voice="male", cleanup=False))


class LifecycleTests(TestCase):
    def test_skip_before_started_defers_model_initialization(self):
        events = Queue()
        factory = Mock(side_effect=IteratorEngine)
        runtime = VoXtreamAPI(events.put, factory)
        self.addCleanup(runtime.close)
        with runtime._condition:
            selection("skip").execute(runtime)
            runtime.skip("skip", 0)
        self.assertEqual([events.get(timeout=1)["event"] for _ in range(2)], ["started", "completed"])
        factory.assert_not_called()
        selection("next").execute(runtime)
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

                runtime = VoXtreamAPI(emit, FailedEngine)
                try:
                    with self.assertLogs("tts_core.runtime", level="WARNING") as logs:
                        selection("bad", text="fail" if target == "error" else "ok").execute(runtime)
                        self.assertTrue(failed.wait(2))
                        selection("good").execute(runtime)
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

        runtime = VoXtreamAPI(output.put, engine)
        selection("one").execute(runtime)
        self.assertTrue(started.wait(1))
        self.assertFalse(runtime.close(timeout=0))
        release.set()
        self.assertTrue(runtime.close())
        self.assertEqual(output.get(timeout=1)["event"], "started")
        with self.assertRaises(Empty):
            output.get_nowait()
        with self.assertRaises(RuntimeError):
            selection("two").execute(runtime)

    def test_only_latest_request_runs_after_a_burst_during_startup(self):
        started, release, output = Event(), Event(), Queue()

        def engine():
            started.set()
            release.wait(5)
            return IteratorEngine()

        runtime = VoXtreamAPI(output.put, engine)
        self.addCleanup(runtime.close)
        self.addCleanup(release.set)
        selection("old").execute(runtime)
        self.assertTrue(started.wait(2))
        self.assertEqual(output.get(timeout=1)["id"], "old")
        selection("middle").execute(runtime)
        selection("latest").execute(runtime)
        runtime.cancel("old")
        runtime.skip("middle", 0)
        release.set()
        events = [output.get(timeout=2) for _ in range(3)]
        self.assertEqual([(event["id"], event["event"]) for event in events], [
            ("latest", "started"), ("latest", "audio"), ("latest", "completed"),
        ])

    def test_wire_requires_utf8(self):
        raw = '{"action":"cancel","id":"one"}'
        with self.assertRaises(ValueError):
            Bridge.parse_command(raw.encode("utf-16"))

    def test_invalid_request_does_not_cancel_valid_pending_work(self):
        output = Queue()
        runtime = VoXtreamAPI(output.put, IteratorEngine)
        self.addCleanup(runtime.close)
        invalid = (
            {"speakingRate": 9}, {"speakingRate": float("nan")}, {"speakingRate": True},
            {"language": "bad"}, {"id": ""}, {"text": " "}, {"text": "a" * 24001},
            {"cleanup": 1}, {"voice": ""},
        )
        with runtime._condition:
            selection("valid").execute(runtime)
            for fields in invalid:
                with self.subTest(fields=list(fields)), self.assertRaises(ValueError):
                    message = selection("invalid").model_dump(by_alias=True)
                    if "id" in fields:
                        message.update(fields)
                    else:
                        message["params"].update(fields)
                    Bridge.parse_command(json.dumps(message).encode()).execute(runtime)
        events = [output.get(timeout=2) for _ in range(3)]
        self.assertEqual([event["id"] for event in events], ["valid"] * 3)
        self.assertEqual(events[-1]["event"], "completed")

    def test_stop_during_engine_start_allows_next_request(self):
        started, release, output = Event(), Event(), Queue()

        def engine():
            started.set()
            if not release.wait(5):
                raise RuntimeError("Engine fixture was not released.")
            return IteratorEngine()

        runtime = VoXtreamAPI(output.put, engine)
        try:
            selection("old").execute(runtime)
            self.assertTrue(started.wait(2))
            self.assertEqual(output.get(timeout=2), {"id": "old", "event": "started", "totalSentences": 1})
            runtime.cancel("old")
            selection("next").execute(runtime)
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
