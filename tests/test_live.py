import os
from importlib import import_module
from queue import Queue
from threading import Event
from unittest import TestCase, skipUnless
from unittest.mock import patch

from huggingface_hub.errors import LocalEntryNotFoundError

from tts_core import SpeechRequest, SpeechRuntime, SynthesisError, VoXtreamEngine, const


@skipUnless(os.getenv("ISKAN_LIVE") == "1", "requires prepared VoXtream3 weights")
class LiveSynthesisTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = VoXtreamEngine()
        cls.generator = cls.engine._backend._generator

    def test_multilingual_catalog_matches_the_loaded_model(self):
        self.assertEqual(set(const.LANGUAGES), set(self.generator.languages))
        for language in ("de", "ja"):
            with self.subTest(language=language):
                text = const.LANGUAGES[language]["sample"]
                self.assertTrue(list(self.engine.iter_pcm(text, language, "male", Event())))

    def test_wrapped_cache_error_suggests_preparing_the_language(self):
        error = OSError("Could not load the model")
        error.__cause__ = LocalEntryNotFoundError("The model is absent from the cache")
        text = const.LANGUAGES["th"]["sample"]
        with (
            patch.object(self.generator, "generate_stream", side_effect=error),
            self.assertRaisesRegex(SynthesisError, "--prepare --language th"),
        ):
            list(self.engine.iter_pcm(text, "th", "male", Event()))

    def test_other_io_errors_keep_their_type(self):
        text = const.LANGUAGES["th"]["sample"]
        with (
            patch.object(self.generator, "generate_stream", side_effect=PermissionError("Access denied")),
            self.assertRaisesRegex(PermissionError, "Access denied"),
        ):
            list(self.engine.iter_pcm(text, "th", "male", Event()))

    def test_frame_limit_is_not_success(self):
        with (
            patch.object(self.generator.config, "max_audio_length_ms", 480),
            self.assertRaisesRegex(SynthesisError, "duration limit"),
        ):
            list(self.engine.iter_pcm("extraordinary", "en", "male", Event()))

    def test_phone_limit_keeps_whole_text(self):
        _, encoding = self.engine._prompt("male")
        text = "This is a test. Here is another sentence. The final message."
        utterance = self.engine._backend._synthesize_utterance
        completed_parts = []

        def capture(path, encoding, part, language, cancel, speaking_rate):
            yield from utterance(path, encoding, part, language, cancel, speaking_rate)
            completed_parts.append(part)

        with (
            patch.object(self.generator.config, "max_phone_tokens", encoding[0].shape[-1] + 30),
            patch.object(self.engine._backend, "_synthesize_utterance", side_effect=capture),
        ):
            self.assertTrue(list(self.engine.iter_pcm(text, "en", "male", Event())))
        self.assertGreater(len(completed_parts), 1)
        self.assertEqual(" ".join(completed_parts), text)

    def test_skip_discards_remaining_parts_of_current_group(self):
        _, encoding = self.engine._prompt("male")
        first = "This is a test. Here is another sentence. The final message."
        second = "Skip worked."
        events = Queue()
        request = SpeechRequest("skip", f"{first} {second}", "en", "male", False)

        def emit(event):
            if event["event"] == "audio":
                if event["sentenceIndex"] == 0:
                    runtime.skip(request.request_id, 0)
                runtime.consumed(request.request_id)
            events.put(event)

        with (
            patch.object(const, "PLAYBACK_GROUP_MAX_CHARS", len(first)),
            patch.object(self.generator.config, "max_phone_tokens", encoding[0].shape[-1] + 30),
            patch.object(self.generator, "generate_stream", wraps=self.generator.generate_stream) as synth,
        ):
            runtime = SpeechRuntime(emit, lambda: self.engine)
            try:
                runtime.submit(request)
                self.assertEqual(events.get(timeout=10)["totalSentences"], 2)
                self.assertEqual(events.get(timeout=10)["sentenceIndex"], 0)
                event = events.get(timeout=10)
                self.assertEqual(event["sentenceIndex"], 1)
                while event["event"] == "audio":
                    self.assertEqual(event["sentenceIndex"], 1)
                    event = events.get(timeout=10)
                self.assertEqual(event["event"], "completed")
            finally:
                runtime.close()
            parts = [call.kwargs["text"] for call in synth.call_args_list]
        self.assertGreaterEqual(len(parts), 3)
        self.assertEqual((parts[0], parts[-1]), (first, second))
        self.assertTrue(all(not part.endswith("The final message.") for part in parts[1:-1]))

    def test_cancellation_and_next_utterance(self):
        stop = Event()
        stream = self.engine.iter_pcm("Проверка отмены синтеза.", "ru", "male", stop)
        self.assertTrue(next(stream))
        stop.set()
        self.assertEqual(list(stream), [])
        self.assertTrue(list(self.engine.iter_pcm("Следующий запрос.", "ru", "female", Event())))

    def test_factory_restores_hooks_when_initialization_fails(self):
        factory = import_module("tts_core.synthesis.voxtream_generator")
        generator, setup = factory.generator, factory.setup

        original_encoder, original_lookup = generator.load_speaker_encoder, setup.hf_hub_download

        class Assets:
            def folder(self, repo):
                return "/unused"

            def model_file(self, repo, name):
                return name

        def fail(config, rates):
            self.assertFalse(config.cache_prompt)
            self.assertEqual(generator.load_speaker_encoder(config=config, device="cpu", dtype=None), "encoder")
            self.assertEqual(setup.hf_hub_download(config.mimi_repo, config.mimi_name), config.mimi_name)
            raise RuntimeError("fixture")

        with patch.object(generator, "SpeechGenerator", side_effect=fail), self.assertRaisesRegex(RuntimeError, "fixture"):
            factory.VoXtreamGeneratorFactory(lambda checkpoint: "encoder").create(Assets())
        self.assertIs(generator.load_speaker_encoder, original_encoder)
        self.assertIs(setup.hf_hub_download, original_lookup)
