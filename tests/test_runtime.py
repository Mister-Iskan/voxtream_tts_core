from base64 import b64decode
from queue import Empty, Queue
from threading import Event
from unittest import TestCase

from tts_core.runtime import (
    SpeechRequest,
    SpeechRuntime,
    prepare_playback_groups,
)
from tts_core.synthesis import SynthesisError

from tts_core import const


def request(request_id: str, text: str) -> SpeechRequest:
    return SpeechRequest(request_id, text, "ru", "female", True)


class SpeechRuntimeTests(TestCase):
    def test_prefetch_waits_for_playback_capacity_and_resumes(self):
        events = Queue()
        calls = Queue()

        class FakeEngine:
            sample_rate = 24_000

            def iter_pcm(self, text: str, language: str, voice: str, cancel: Event, *, speaking_rate: float):
                calls.put((voice, speaking_rate))
                yield b"\x02\x01"

        runtime = SpeechRuntime(events.put, FakeEngine)
        self.addCleanup(runtime.close)
        long_text = " ".join(["Слова для проверки ограниченной очереди. " * 4] * 16)
        runtime.submit(request("chapter", long_text)._replace(speaking_rate=5.1))
        started = events.get(timeout=2)
        self.assertGreater(started["totalSentences"], const.PREFETCH_PACKETS)
        for index in range(const.PREFETCH_PACKETS):
            self.assertEqual(events.get(timeout=2)["sentenceIndex"], index)
            self.assertEqual(calls.get(timeout=2), ("female", 5.1))
        with self.assertRaises(Empty):
            events.get(timeout=0.15)
        runtime.consumed("chapter")
        self.assertEqual(events.get(timeout=2)["sentenceIndex"], const.PREFETCH_PACKETS)

    def test_new_request_cancels_the_old_and_keeps_engine(self):
        received = Queue()
        started = Event()
        engine_calls = []

        class FakeEngine:
            sample_rate = 24_000

            def __init__(self) -> None:
                engine_calls.append("init")

            def iter_pcm(self, text: str, language: str, voice: str, cancel: Event, *, speaking_rate: float):
                if text == "старый":
                    started.set()
                    cancel.wait(timeout=2)
                yield b"\x02\x01"

        runtime = SpeechRuntime(received.put, FakeEngine)
        self.addCleanup(runtime.close)
        runtime.submit(request("old", "старый"))
        self.assertEqual(received.get(timeout=2)["event"], "started")
        self.assertTrue(started.wait(timeout=2))
        runtime.submit(request("new", "новый"))
        events = [received.get(timeout=2) for _ in range(3)]
        self.assertEqual([(item["id"], item["event"]) for item in events], [("new", "started"), ("new", "audio"), ("new", "completed")])
        self.assertEqual(engine_calls, ["init"])

    def test_cleanup_preserves_numbers(self):
        source = "**В 19 веке.** Значение меньше 3, а затем выросло до 429."
        chunks = prepare_playback_groups(request("numbers", source))
        self.assertEqual(" ".join(chunks), "В 19 веке. Значение меньше 3, а затем выросло до 429.")

    def test_cleanup_joins_only_adjacent_line_break_hyphenation(self):
        source = "Длинное предло-\nжение, полу\u00ad\nстрока и само\u00adлёт. Сине-зелёный. Продолже-\n\nНовый абзац."
        chunks = prepare_playback_groups(request("wrapped", source))
        self.assertEqual(" ".join(chunks), "Длинное предложение, полустрока и самолёт. Сине-зелёный. Продолже- Новый абзац.")

    def test_playback_grouping_preserves_short_and_long_text(self):
        first = "Это проверка быстрого старта."
        second = "Диктор не ждёт, пока будет озвучен весь абзац."
        prepared = request("first", f"{first} {second}")
        self.assertEqual(prepare_playback_groups(prepared), [prepared.text])
        long_text = "А" * (const.PLAYBACK_GROUP_MAX_CHARS * 3)
        chunks = prepare_playback_groups(request("unbroken", long_text))
        self.assertEqual("".join(chunks), long_text)
        self.assertTrue(all(0 < len(chunk) <= const.PLAYBACK_GROUP_MAX_CHARS for chunk in chunks))

    def test_playback_grouping_prefers_the_last_punctuation_before_the_limit(self):
        first = f"{'А' * 380}. {'Б' * 98}!"
        second = " ".join(["бета"] * 70)
        prepared = request("punctuation", f"{first} {second}")
        self.assertEqual(prepare_playback_groups(prepared), [first, second])

    def test_playback_grouping_uses_a_space_before_a_long_word(self):
        word = "Б" * (const.PLAYBACK_GROUP_MAX_CHARS - 1)
        prepared = request("space", f"Начало {word} дальше")
        self.assertEqual(prepare_playback_groups(prepared), ["Начало", word, "дальше"])

    def test_worker_accepts_another_request_after_error_event_cannot_be_written(self):
        events = Queue()
        broken_pipe = Event()

        class FakeEngine:
            sample_rate = 24_000

            def iter_pcm(self, text: str, language: str, voice: str, cancel: Event, *, speaking_rate: float):
                if text == "Ошибка.":
                    raise SynthesisError("fixture failure")
                yield b"\x02\x01"

        def emit(event: dict[str, object]) -> None:
            if event["event"] == "error":
                broken_pipe.set()
                raise BrokenPipeError()
            events.put((event["id"], event["event"]))

        runtime = SpeechRuntime(emit, FakeEngine)
        self.addCleanup(runtime.close)
        runtime.submit(request("failed", "Ошибка."))
        self.assertEqual(events.get(timeout=2), ("failed", "started"))
        self.assertTrue(broken_pipe.wait(timeout=2))

        runtime.submit(request("next", "Дальше."))
        self.assertEqual([events.get(timeout=2) for _ in range(3)], [
            ("next", "started"), ("next", "audio"), ("next", "completed"),
        ])

    def test_pcm_is_emitted_before_model_finishes_the_fragment(self):
        events = Queue()
        rates = Queue()
        finish = Event()
        marker = b"\x02\x01" * 1920

        class FakeStreamingEngine:
            sample_rate = 24_000

            def iter_pcm(self, text: str, language: str, voice: str, cancel: Event, *, speaking_rate: float):
                rates.put(speaking_rate)
                for _ in range(3):
                    yield marker
                if finish.wait(timeout=2) and not cancel.is_set():
                    yield marker

        runtime = SpeechRuntime(events.put, FakeStreamingEngine)
        self.addCleanup(runtime.close)
        self.addCleanup(finish.set)
        runtime.submit(request("stream", "Длинный фрагмент.")._replace(speaking_rate=3.4))
        self.assertEqual(events.get(timeout=2)["event"], "started")
        first = events.get(timeout=1)
        self.assertEqual((first["mimeType"], first["sampleRate"], first["sentenceIndex"]), ("audio/pcm", 24_000, 0))
        self.assertEqual(rates.get(timeout=1), 3.4)
        self.assertEqual(b64decode(first["audioBase64"]), marker * 3)
        finish.set()
        self.assertEqual(b64decode(events.get(timeout=1)["audioBase64"]), marker)
        self.assertEqual(events.get(timeout=1)["event"], "completed")

    def test_pcm_cancels_when_the_client_stops_returning_credits(self):
        events = Queue()
        released = Event()

        class FakeStreamingEngine:
            sample_rate = 24_000

            def iter_pcm(self, text: str, language: str, voice: str, cancel: Event, *, speaking_rate: float):
                try:
                    while not cancel.is_set():
                        yield bytes(46_080)
                finally:
                    released.set()

        runtime = SpeechRuntime(events.put, FakeStreamingEngine)
        self.addCleanup(runtime.close)
        runtime.submit(request("blocked", "Чтение без подтверждений."))
        self.assertEqual(events.get(timeout=2)["event"], "started")
        for _ in range(const.PREFETCH_PACKETS):
            self.assertEqual(events.get(timeout=1)["event"], "audio")
        with self.assertRaises(Empty):
            events.get(timeout=0.15)
        runtime.cancel("blocked")
        self.assertTrue(released.wait(timeout=1))
        self.assertTrue(events.empty())

    def test_skip_releases_current_stream_without_dropping_the_next_group(self):
        events = Queue()
        skipped = Event()
        next_group = Event()
        finish = Event()
        marker = bytes(46_080)

        class FakeStreamingEngine:
            sample_rate = 24_000

            def iter_pcm(self, text: str, language: str, voice: str, cancel: Event, *, speaking_rate: float):
                if text.startswith("А"):
                    yield marker[:11_520]
                    if cancel.wait(timeout=2):
                        skipped.set()
                    return
                next_group.set()
                finish.wait(timeout=2)
                if not cancel.is_set():
                    yield marker

        runtime = SpeechRuntime(events.put, FakeStreamingEngine)
        self.addCleanup(runtime.close)
        self.addCleanup(finish.set)
        text = f"{'А' * 480}. {'Б' * 480}."
        runtime.submit(request("skip", text))
        self.assertEqual(events.get(timeout=2)["totalSentences"], 2)
        self.assertEqual(events.get(timeout=2)["sentenceIndex"], 0)
        runtime.skip("skip", 0)
        self.assertTrue(skipped.wait(timeout=1))
        self.assertTrue(next_group.wait(timeout=1))
        runtime.skip("skip", 0)
        finish.set()
        self.assertEqual(events.get(timeout=1)["sentenceIndex"], 1)
        self.assertEqual(events.get(timeout=1)["event"], "completed")
