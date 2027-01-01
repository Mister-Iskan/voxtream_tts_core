import os
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from tts_core import const
from tts_core.protocol import SpeakCommand, SpeakParams
from tts_core.runtime import VoXtreamAPI
from tts_core.synthesis import SynthesisError
from tts_core.synthesis.voxtream_bootstrap import create_voxtream_wrapper, import_backend


@skipUnless(os.getenv("VOXTREAM3_LIVE") == "1", "requires prepared VoXtream3 weights")
class LiveSynthesisTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = create_voxtream_wrapper(language="ru")
        cls.generator = cls.engine._generator

    def test_russian_stress_survives_startup_and_is_reused(self):
        frontends = self.generator.ctx.frontends
        with patch.object(import_backend().stress, "load", side_effect=AssertionError("second load")):
            self.assertEqual(frontends.russian_stress("такая", ["такая"]), ["так+ая"])

    def test_multilingual_catalog_matches_the_loaded_model(self):
        self.assertEqual(set(const.LANGUAGES), set(self.generator.languages))
        for language in ("de", "ja"):
            with self.subTest(language=language):
                text = const.LANGUAGES[language]["sample"]
                self.assertTrue(list(self.engine.iter_pcm(text, language, "male", Event())))

    def test_wrapped_cache_error_suggests_preparing_the_language(self):
        from huggingface_hub.errors import LocalEntryNotFoundError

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
        utterance = self.engine._synthesize_utterance
        completed_parts = []

        def capture(path, encoding, part, language, cancel, speaking_rate):
            yield from utterance(path, encoding, part, language, cancel, speaking_rate)
            completed_parts.append(part)

        with (
            patch.object(self.generator.config, "max_phone_tokens", encoding[0].shape[-1] + 30),
            patch.object(self.engine, "_synthesize_utterance", side_effect=capture),
        ):
            self.assertTrue(list(self.engine.iter_pcm(text, "en", "male", Event())))
        self.assertGreater(len(completed_parts), 1)
        self.assertEqual(" ".join(completed_parts), text)

    def test_skip_discards_remaining_parts_of_current_group(self):
        _, encoding = self.engine._prompt("male")
        first = "This is a test. Here is another sentence. The final message."
        second = "Skip worked."
        events = Queue()
        params = SpeakParams(text=f"{first} {second}", language="en", voice="male", cleanup=False)
        request = SpeakCommand(id="skip", params=params)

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
            runtime = VoXtreamAPI(emit, lambda: self.engine)
            try:
                request.execute(runtime)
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


class GeneratorSetupTests(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        os.environ.pop("VOXTREAM_PROMPT_CACHE", None)

    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1", "PYTHAINLP_OFFLINE": "1"}):
            cls.backend = import_backend()

    def test_cpu_profiles(self):
        profile = self.backend.cpu_profile
        self.assertEqual(profile("win32", 1), (1, 1))
        self.assertEqual(profile("win32", 4), (3, 1))
        self.assertEqual(profile("darwin", 8), (4, 2))

    def test_cpu_profile_applies_separate_limits_to_all_gguf_stacks(self):
        wrapper = self.backend.VoXtreamWrapper.__new__(self.backend.VoXtreamWrapper)
        wrapper._generator = Mock()
        model = wrapper._generator.model
        with patch.object(self.backend, "set_num_threads") as set_torch:
            wrapper._apply_profile(self.backend.Profile(1, 3))
        set_torch.assert_called_once_with(1)
        for stack in (model.temp_former, model.dep_former, model.mog_head.mlp, wrapper._generator.mimi.decoder_transformer):
            stack.set_threads.assert_called_once_with(3)

    def test_voice_encoders_are_loaded_only_on_first_cache_miss(self):
        wrapper = self.backend.VoXtreamWrapper.__new__(self.backend.VoXtreamWrapper)
        wrapper._generator = Mock()
        wrapper._assets = Mock()
        wrapper._download = False
        wrapper._threads = 2
        generator = self.backend.generator
        context = wrapper._generator.ctx

        def build(config, rates):
            context.config = config
            context.mimi_prompt = generator.load_mimi_model(config=config)
            context.spk_enc = generator.load_speaker_encoder(config=config)
            return wrapper._generator

        with (
            patch.dict(os.environ, {"VOXTREAM_PROMPT_CACHE": "voices"}),
            patch.object(generator, "SpeechGenerator", side_effect=build),
            patch.object(self.backend, "configure_cpu_threads"),
            patch.object(self.backend.setup, "load_mimi_model") as codec,
            patch.object(self.backend, "load_speaker_encoder") as speaker,
        ):
            wrapper._create_generator()
            codec.assert_not_called()
            speaker.assert_not_called()
            wrapper.encode_prompt(Path("first.mp3"))
            wrapper.encode_prompt(Path("second.mp3"))
            codec.assert_called_once()
            speaker.assert_called_once()
            self.assertFalse(speaker.call_args.kwargs["download"])

    def test_next_frontend_runs_once_and_restores_original(self):
        from tts_core.synthesis.lookahead import prepare_ahead

        native = Mock()
        output = native.g2p.return_value.return_value
        output.text, output.words = "вода", ["вода"]
        native.russian_stress.return_value = ["вод+а"]
        context = Mock(frontends=native)
        with prepare_ahead(context, "ru") as schedule:
            schedule("вода́")
            self.assertIs(context.frontends.g2p("ru")("вода"), output)
            self.assertEqual(context.frontends.russian_stress("вода", ["вода"]), ["вод+а"])
        self.assertIs(context.frontends, native)
        native.g2p.return_value.assert_called_once_with("вода")
        native.russian_stress.assert_called_once_with("вода", ["вода"])

    def test_english_preparation_uses_normalized_text_and_keeps_split_parts(self):
        from tts_core.synthesis.lookahead import prepare_ahead

        native = Mock()
        native.phonemize.side_effect = lambda text, language: text
        context = Mock(phonemizer=native)
        with prepare_ahead(context, "en") as schedule:
            schedule("only 2")
            self.assertEqual(context.phonemizer.phonemize("rest", language="en-us"), "rest")
            self.assertEqual(context.phonemizer.phonemize("only two", language="en-us"), "only two")
        self.assertIs(context.phonemizer, native)
        self.assertEqual(native.phonemize.call_count, 2)

    def test_prompt_cache_handles_changed_content_and_damaged_entries(self):
        import torch
        from tts_core.synthesis.prompt_cache import cached_prompt

        encode = Mock(return_value=(torch.ones(1, 32, 120, dtype=torch.int64), torch.ones(1, 192)))
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"VOXTREAM_PROMPT_CACHE": directory}):
            cached_prompt(b"sample", encode)
            self.assertTrue(torch.equal(cached_prompt(b"sample", encode)[0], encode.return_value[0]))
            encode.assert_called_once()
            next(Path(directory).glob("*.safetensors")).write_bytes(b"partial")
            cached_prompt(b"sample", encode)
            cached_prompt(b"changed", encode)
            self.assertEqual(encode.call_count, 3)

    def test_missing_weights_suggest_prepare_before_generator_init(self):
        error = self.backend.LocalEntryNotFoundError("missing")
        with (
            patch("tts_core.synthesis.assets.snapshot_download", side_effect=error),
            self.assertRaisesRegex(SynthesisError, "--prepare"),
        ):
            self.backend.VoXtreamWrapper(download=False)

    def test_only_russian_startup_preloads_verified_stress(self):
        wrapper = self.backend.VoXtreamWrapper
        with (
            patch.object(wrapper, "_create_generator") as create,
            patch.object(self.backend, "CheckedFrontend"),
            patch.object(self.backend, "LanguageFrontends") as frontends,
            patch.object(self.backend, "ModelAssets") as assets,
            patch.object(self.backend.stress, "koziev_folder", return_value=Path("verified")),
        ):
            wrapper(language="en")
            wrapper(language="ru", download=True)
            frontends.assert_not_called()
            assets.return_value.verify_accent_copy.side_effect = SynthesisError("bad copy")
            with self.assertRaisesRegex(SynthesisError, "bad copy"):
                wrapper(language="ru")
            frontends.assert_not_called()
            assets.return_value.verify_accent_copy.side_effect = None
            engine = wrapper(language="ru")
            engine._ensure_language_resources("ru")
            self.assertEqual(assets.return_value.verify_accent_copy.call_count, 2)
            frontends.return_value.russian_stress.assert_called_once_with("", [])
            self.assertIs(create.return_value.ctx.frontends, frontends.return_value)

    def test_unicode_russian_model_uses_bytes_on_startup_and_language_switch(self):
        import pycrfsuite

        class FileTagger:
            def open(self, name):
                raise ValueError(f"Error opening model file {name!r}")

            def open_inmemory(self, data):
                loaded.append(data)

        def load(*, threads):
            self.assertIn(threads, (1, 2))
            pycrfsuite.Tagger().open(str(model))
            return object()

        loaded = []
        wrapper = self.backend.VoXtreamWrapper
        with (
            TemporaryDirectory(prefix="тест ") as directory,
            patch.object(wrapper, "_create_generator") as create,
            patch.object(self.backend, "CheckedFrontend"),
            patch.object(self.backend, "ModelAssets"),
            patch.object(self.backend.stress, "koziev_folder", return_value=Path(directory)),
            patch.object(self.backend.stress, "load", side_effect=load),
            patch.object(pycrfsuite, "Tagger", FileTagger),
        ):
            model = Path(directory) / "rupostagger.model"
            model.write_bytes(b"test model")
            for language in ("ru", "en"):
                create.return_value.ctx.frontends = self.backend.LanguageFrontends()
                engine = wrapper(language=language)
                engine._ensure_language_resources("ru")
                engine._ensure_language_resources("ru")
                self.assertIs(pycrfsuite.Tagger, FileTagger)
        self.assertEqual(loaded, [b"test model", b"test model"])

    def test_unindexed_mp3_uses_complete_audio_frames_not_estimated_duration(self):
        tag = b"ID3\x03\x00\x00\x00\x00\x40\x00" + bytes(8192)
        frame_48khz = b"\xff\xfb\x94\xc4" + bytes(380)
        frame_44khz = b"\xff\xfb\xb2\xc4" + bytes(623)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sample.mp3"
            for audio in (frame_48khz * 125, frame_48khz * 833, frame_44khz * 721):
                with self.subTest(size=len(audio)):
                    path.write_bytes(tag + audio + b"TAG" + bytes(125))
                    self.backend.VoXtreamWrapper.validate_mp3(path)
            for audio in (frame_48khz * 124, frame_48khz * 834, (frame_44khz * 721)[:-1]):
                with self.subTest(size=len(audio)), self.assertRaises(SynthesisError):
                    path.write_bytes(tag + audio)
                    self.backend.VoXtreamWrapper.validate_mp3(path)

    def test_truncated_voice_cannot_pass_by_header_alone(self):
        import numpy as np
        import soundfile

        with TemporaryDirectory() as directory:
            path = Path(directory) / "sample.mp3"
            sample_rate = 48_000
            frames = np.zeros(10 * sample_rate, dtype="float32")
            soundfile.write(path, frames, sample_rate)
            self.backend.VoXtreamWrapper.validate_mp3(path)
            data = path.read_bytes()
            path.write_bytes(data[:len(data) // 2])
            with self.assertRaises(SynthesisError):
                self.backend.VoXtreamWrapper.validate_mp3(path)

    def test_silero_loads_from_a_stream_for_unicode_paths(self):
        from shutil import copyfile

        with TemporaryDirectory(prefix="тест модели ") as directory:
            package = Path(directory)
            source = self.backend.files("silero_vad.data").joinpath("silero_vad.jit")
            copyfile(source, package / "silero_vad.jit")
            with (
                patch.object(self.backend, "files", return_value=package),
                patch.object(self.backend.jit, "load", wraps=self.backend.jit.load) as load,
            ):
                detector = self.backend._load_silero_vad()
            self.assertFalse(detector.training)
            self.assertTrue(load.call_args.args[0].closed)

    def test_wrapper_restores_hooks_when_initialization_fails(self):
        generator, setup = self.backend.generator, self.backend.setup

        original_encoder, original_lookup = generator.load_speaker_encoder, setup.hf_hub_download
        original_vad = generator.load_silero_vad
        transformer = self.backend.model.get_llama3_2

        class Assets:
            def folder(self, repo):
                return "/unused"

            def model_file(self, repo, name):
                return name

        def fail(config, rates):
            self.assertFalse(config.cache_prompt)
            self.assertIs(generator.load_silero_vad, self.backend._load_silero_vad)
            with patch.object(self.backend.model.llama3_2, "llama3_2") as build:
                self.backend.model.MODEL_POOL["phone_former"]()
                self.assertEqual(build.call_args.kwargs["vocab_size"], 1)
            self.assertEqual(generator.load_speaker_encoder(config=config, device="cpu", dtype=None), "encoder")
            self.assertEqual(setup.hf_hub_download(config.mimi_repo, config.mimi_name), config.mimi_name)
            raise RuntimeError("fixture")

        with (
            patch.object(self.backend, "ModelAssets", return_value=Assets()),
            patch.object(self.backend, "load_speaker_encoder", return_value="encoder") as encoder,
            patch.object(generator, "SpeechGenerator", side_effect=fail),
            self.assertRaisesRegex(RuntimeError, "fixture"),
        ):
            self.backend.VoXtreamWrapper(download=False)
        self.assertFalse(encoder.call_args.kwargs["download"])
        self.assertIs(generator.load_speaker_encoder, original_encoder)
        self.assertIs(generator.load_silero_vad, original_vad)
        self.assertIs(setup.hf_hub_download, original_lookup)
        self.assertIs(self.backend.model.get_llama3_2, transformer)

    def test_whole_text_keeps_selected_language_and_manual_stress(self):
        source = "Позвони́ и проверь не-ASCII символы."
        engine = self.backend.VoXtreamWrapper.__new__(self.backend.VoXtreamWrapper)
        engine._ensure_language_resources = Mock()
        engine._synthesize_utterance = Mock(return_value=(b"audio",))
        path, encoding, cancel = Path("voice.flac"), object(), Event()
        with patch.object(engine, "_prompt", return_value=(path, encoding)):
            for language, expected in (("ru", "Позвон+и и проверь не-ASCII символы."), ("en", source)):
                with self.subTest(language=language):
                    frames = engine.iter_pcm(source, language, "female", cancel, speaking_rate=4.5)
                    self.assertEqual(list(frames), [b"audio"])
                    engine._synthesize_utterance.assert_called_once_with(
                        path, encoding, expected, language, cancel, 4.5,
                    )
                    engine._synthesize_utterance.reset_mock()

    def test_custom_voice_is_resolved_inside_the_configured_directory(self):
        with TemporaryDirectory() as directory:
            engine = self.backend.VoXtreamWrapper.__new__(self.backend.VoXtreamWrapper)
            engine._voices_dir = Path(directory)
            engine._prompt_key = engine._prompt_encoding = None
            engine._voices = {}
            engine.validate_mp3 = Mock()
            engine.encode_prompt = Mock()
            path = engine._voices_dir / "sample.mp3"
            path.write_bytes(b"fixture")
            expected = (path, engine.encode_prompt.return_value)
            self.assertEqual(engine._prompt("sample.mp3"), expected)
            self.assertEqual(engine._prompt("sample.mp3"), expected)
            snapshot = engine.validate_mp3.call_args.args[0]
            self.assertNotEqual(snapshot, path)
            self.assertFalse(snapshot.exists())
            engine.encode_prompt.assert_called_once_with(snapshot)
            with self.assertRaisesRegex(SynthesisError, "MP3 filename"):
                engine._prompt("../sample.mp3")
            with self.assertRaisesRegex(SynthesisError, "MP3 filename"):
                engine._prompt(r"folder\sample.mp3")
            (engine._voices_dir / "folder.mp3").mkdir()
            for name in ("missing.mp3", "folder.mp3"):
                with self.subTest(name=name), self.assertRaisesRegex(SynthesisError, "Voice sample not found"):
                    engine._prompt(name)

    def test_voice_replacement_between_validation_and_encoding(self):
        with TemporaryDirectory() as root:
            directory = Path(root)
            path = directory / "voice.mp3"
            path.write_bytes(b"first")
            engine = self.backend.VoXtreamWrapper.__new__(self.backend.VoXtreamWrapper)
            engine._voices_dir = directory
            engine._prompt_key = engine._prompt_encoding = None
            engine._voices = {}
            engine.validate_mp3 = Mock()
            engine.encode_prompt = Mock()
            snapshots = []

            def validate(snapshot):
                snapshots.append(snapshot)
                replacement = directory / "replacement"
                replacement.write_bytes(b"second")
                os.replace(replacement, path)

            engine.validate_mp3.side_effect = validate
            engine.encode_prompt.side_effect = Path.read_bytes
            self.assertEqual(engine._prompt("voice.mp3")[1], b"first")
            self.assertFalse(snapshots[0].exists())
            self.assertEqual(engine._prompt("voice.mp3")[1], b"second")
            path.unlink()
            path.symlink_to(snapshots[0])
            with self.assertRaises(SynthesisError):
                engine._prompt("voice.mp3")
