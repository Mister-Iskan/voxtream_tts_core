from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Queue
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from tts_core import const
from tts_core.protocol import SpeakCommand, SpeakParams
from tts_core.runtime import VoXtreamAPI
from tts_core.session import SpeechSession
from tts_core.synthesis import SynthesisError


def request(request_id: str, text: str, *, rate: float = const.DEFAULT_SPEAKING_RATE) -> SpeakCommand:
    params = SpeakParams(text=text, language="ru", voice="female", cleanup=True, speakingRate=rate)
    return SpeakCommand(id=request_id, params=params)


class VoXtreamAPITests(TestCase):
    def test_v2_only_synthesizes_five_groups_ahead_and_discards_skipped_audio(self):
        events = Queue()
        calls = Queue()

        class Engine:
            sample_rate = 24_000

            def iter_pcm(self, text, *args, **kwargs):
                calls.put(text)
                yield bytes(11520)

        runtime = VoXtreamAPI(events.put, Engine)
        self.addCleanup(runtime.close)
        params = SpeakParams(text="Один.", language="ru", voice="male", cleanup=True, streamVersion=2)
        with (
            patch.object(const, "STREAM_PACKETS", 1),
            patch.object(runtime, "prepare_playback_groups", return_value=list("abcdefgh")),
        ):
            runtime.speak("read", params)
            self.assertEqual(events.get(timeout=1)["event"], "started")
            self.assertEqual(events.get(timeout=1)["event"], "ready")
            self.assertEqual(events.get(timeout=1)["sentenceIndex"], 0)
            self.assertEqual([calls.get(timeout=1) for _ in range(6)], list("abcdef"))
            with self.assertRaises(Empty):
                calls.get(timeout=0.1)
            runtime.skip("read", 3)
            for index in range(4, 8):
                runtime.consumed("read")
                self.assertEqual(events.get(timeout=1)["sentenceIndex"], index)
            self.assertEqual(events.get(timeout=1)["event"], "completed")

    def test_v2_cancellation_interrupts_full_audio_queue(self):
        params = SpeakParams(text="Один.", language="ru", voice="male", cleanup=True, streamVersion=2)
        session = SpeechSession("read", params)
        session.begin_group(0)
        waiting = Event()
        original_wait = session._capacity.wait

        def wait(timeout=None):
            waiting.set()
            return original_wait(timeout)

        with (
            patch.object(const, "LOOKAHEAD_BYTES", 4),
            patch.object(session._capacity, "wait", side_effect=wait),
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            with self.assertRaises(ValueError):
                session.enqueue(0, bytes(6))
            self.assertTrue(session.enqueue(0, bytes(4)))
            blocked = pool.submit(session.enqueue, 0, bytes(2))
            try:
                self.assertTrue(waiting.wait(1))
            finally:
                session.stop()
            self.assertFalse(blocked.result(timeout=1))
            self.assertIsNone(session.next_packet())

    def test_v2_cancel_loading_reuses_engine_and_reports_ready_before_uniform_audio(self):
        events = Queue()
        loading, resume = Event(), Event()
        packet = b"\x01\x00" * 5760

        class Engine:
            sample_rate = 24_000

            def __init__(self):
                loading.set()
                resume.wait(2)

            def iter_pcm(self, *args, **kwargs):
                yield packet * 6

        runtime = VoXtreamAPI(events.put, Engine)
        self.addCleanup(runtime.close)
        self.addCleanup(resume.set)
        params = SpeakParams(text="Один.", language="ru", voice="male", cleanup=True, streamVersion=2)
        SpeakCommand(id="old", params=params).execute(runtime)
        self.assertTrue(loading.wait(2))
        self.assertEqual(events.get(timeout=1)["event"], "started")
        SpeakCommand(id="new", params=params).execute(runtime)
        resume.set()
        self.assertEqual(events.get(timeout=2)["event"], "started")
        self.assertEqual(events.get(timeout=1), {"event": "ready", "streamVersion": 2, "windowPackets": 20, "id": "new"})
        for _ in range(6):
            self.assertEqual(b64decode(events.get(timeout=1)["audioBase64"]), packet)
        self.assertEqual(events.get(timeout=1)["event"], "completed")

    def test_v2_first_group_ends_early_without_losing_text(self):
        text = ("Утром мы вышли из дома. " * 60).strip()
        params = SpeakParams(text=text, language="ru", voice="male", cleanup=False, streamVersion=2)
        groups = VoXtreamAPI.prepare_playback_groups(params)
        self.assertLessEqual(len(groups[0]), 240)
        self.assertEqual(" ".join(groups), text)

    def test_blocked_packet_waits_for_notification_and_skip_wakes_it(self):
        command = request("blocked", "текст")
        session = SpeechSession(command.request_id, command.params)
        cancelled = session.begin_group(0)
        for _ in range(const.PREFETCH_PACKETS):
            self.assertTrue(session.reserve_audio_slot(cancelled))
        waiting = Event()
        original_wait = session._capacity.wait

        def wait(timeout=None):
            waiting.set()
            return original_wait(timeout)

        with (
            patch.object(session._capacity, "wait", side_effect=wait) as blocked,
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            result = pool.submit(session.reserve_audio_slot, cancelled)
            try:
                self.assertTrue(waiting.wait(1))
                session.skip(0)
                self.assertFalse(result.result(timeout=1))
                blocked.assert_called_with(None)
            finally:
                session.acknowledge_audio()

    def test_prefetch_waits_for_playback_capacity_and_resumes(self):
        events = Queue()
        calls = Queue()

        class FakeEngine:
            sample_rate = 24_000

            def iter_pcm(self, text: str, language: str, voice: str, cancel: Event, *, speaking_rate: float):
                calls.put((voice, speaking_rate))
                yield b"\x02\x01"

        runtime = VoXtreamAPI(events.put, FakeEngine)
        self.addCleanup(runtime.close)
        long_text = " ".join(["Слова для проверки ограниченной очереди. " * 4] * 16)
        request("chapter", long_text, rate=5.1).execute(runtime)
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

        runtime = VoXtreamAPI(received.put, FakeEngine)
        self.addCleanup(runtime.close)
        request("old", "старый").execute(runtime)
        self.assertEqual(received.get(timeout=2)["event"], "started")
        self.assertTrue(started.wait(timeout=2))
        request("new", "новый").execute(runtime)
        events = [received.get(timeout=2) for _ in range(3)]
        self.assertEqual([(item["id"], item["event"]) for item in events], [("new", "started"), ("new", "audio"), ("new", "completed")])
        self.assertEqual(engine_calls, ["init"])

    def test_cleanup_preserves_numbers(self):
        source = "**В 19 веке.** Значение меньше 3, а затем выросло до 429."
        chunks = VoXtreamAPI.prepare_playback_groups(request("numbers", source).params)
        self.assertEqual(" ".join(chunks), "В 19 веке. Значение меньше 3, а затем выросло до 429.")

    def test_cleanup_joins_only_adjacent_line_break_hyphenation(self):
        source = "Длинное предло-\nжение, полу\u00ad\nстрока и само\u00adлёт. Сине-зелёный. Продолже-\n\nНовый абзац."
        chunks = VoXtreamAPI.prepare_playback_groups(request("wrapped", source).params)
        self.assertEqual(" ".join(chunks), "Длинное предложение, полустрока и самолёт. Сине-зелёный. Продолже- Новый абзац.")

    def test_playback_grouping_preserves_short_and_long_text(self):
        first = "Это проверка быстрого старта."
        second = "Диктор не ждёт, пока будет озвучен весь абзац."
        prepared = request("first", f"{first} {second}").params
        self.assertEqual(VoXtreamAPI.prepare_playback_groups(prepared), [prepared.text])
        long_text = "А" * (const.PLAYBACK_GROUP_MAX_CHARS * 3)
        chunks = VoXtreamAPI.prepare_playback_groups(request("unbroken", long_text).params)
        self.assertEqual("".join(chunks), long_text)
        self.assertTrue(all(0 < len(chunk) <= const.PLAYBACK_GROUP_MAX_CHARS for chunk in chunks))

    def test_playback_grouping_prefers_the_last_punctuation_before_the_limit(self):
        first = f"{'А' * 380}. {'Б' * 98}!"
        second = " ".join(["бета"] * 70)
        prepared = request("punctuation", f"{first} {second}").params
        self.assertEqual(VoXtreamAPI.prepare_playback_groups(prepared), [first, second])

    def test_playback_grouping_uses_a_space_before_a_long_word(self):
        word = "Б" * (const.PLAYBACK_GROUP_MAX_CHARS - 1)
        prepared = request("space", f"Начало {word} дальше").params
        self.assertEqual(VoXtreamAPI.prepare_playback_groups(prepared), ["Начало", word, "дальше"])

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

        runtime = VoXtreamAPI(emit, FakeEngine)
        self.addCleanup(runtime.close)
        request("failed", "Ошибка.").execute(runtime)
        self.assertEqual(events.get(timeout=2), ("failed", "started"))
        self.assertTrue(broken_pipe.wait(timeout=2))

        request("next", "Дальше.").execute(runtime)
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

        runtime = VoXtreamAPI(events.put, FakeStreamingEngine)
        self.addCleanup(runtime.close)
        self.addCleanup(finish.set)
        request("stream", "Длинный фрагмент.", rate=3.4).execute(runtime)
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

        runtime = VoXtreamAPI(events.put, FakeStreamingEngine)
        self.addCleanup(runtime.close)
        request("blocked", "Чтение без подтверждений.").execute(runtime)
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

        runtime = VoXtreamAPI(events.put, FakeStreamingEngine)
        self.addCleanup(runtime.close)
        self.addCleanup(finish.set)
        text = f"{'А' * 480}. {'Б' * 480}."
        request("skip", text).execute(runtime)
        self.assertEqual(events.get(timeout=2)["totalSentences"], 2)
        self.assertEqual(events.get(timeout=2)["sentenceIndex"], 0)
        runtime.skip("skip", 0)
        self.assertTrue(skipped.wait(timeout=1))
        self.assertTrue(next_group.wait(timeout=1))
        runtime.skip("skip", 0)
        finish.set()
        self.assertEqual(events.get(timeout=1)["sentenceIndex"], 1)
        self.assertEqual(events.get(timeout=1)["event"], "completed")
