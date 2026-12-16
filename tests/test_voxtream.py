import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

from tts_core.runtime import SpeechRequest, prepare_playback_groups
from tts_core.synthesis import SynthesisError
from tts_core.synthesis.voxtream import VoXtreamEngine, prepare_assets
from tts_core.synthesis.voxtream_bootstrap import (
    _ensure_espeak,
    create_voxtream_backend,
)

from tts_core import const


class VoXtreamEngineTests(TestCase):
    def test_prepare_uses_catalog_unless_languages_are_selected(self):
        for selected, expected in ((None, tuple(const.LANGUAGES)), (["ar", "de"], ("ar", "de"))):
            with self.subTest(selected=selected), patch("tts_core.synthesis.voxtream.VoXtreamEngine") as engine:
                self.assertEqual(prepare_assets(languages=selected), expected)
                engine.assert_called_once_with(voices_dir=const.DEFAULT_VOICES_DIR, download=True)
                calls = engine.return_value.iter_pcm.call_args_list
                self.assertEqual([call.args[:2] for call in calls], [
                    (const.LANGUAGES[language]["sample"], language) for language in expected
                ])

    def test_startup_sets_environment_before_importing_backend(self):
        backend_module = Mock()
        for download, offline in ((False, "1"), (True, "0")):
            def load_backend(name, *, package, expected_offline=offline):
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "-1")
                self.assertEqual(os.environ["HF_HUB_OFFLINE"], expected_offline)
                self.assertEqual(os.environ["HF_HUB_DISABLE_TELEMETRY"], "1")
                self.assertEqual((name, package), (".voxtream_import", "tts_core.synthesis"))
                return Mock(import_backend=Mock(return_value=backend_module))

            with (
                self.subTest(download=download),
                patch.dict(os.environ, {"HF_HUB_OFFLINE": "unexpected"}),
                patch.dict(sys.modules, {"huggingface_hub.constants": None}),
                patch("tts_core.synthesis.voxtream_bootstrap._ensure_espeak"),
                patch("tts_core.synthesis.voxtream_bootstrap.import_module", side_effect=load_backend),
            ):
                self.assertIs(create_voxtream_backend(download=download), backend_module.VoXtreamBackend.return_value)
                backend_module.VoXtreamBackend.assert_called_once_with(download=download)
                backend_module.reset_mock()

    def test_conflicting_preloaded_hub_requires_process_isolation(self):
        with (
            patch.dict(sys.modules, {"huggingface_hub.constants": Mock(HF_HUB_OFFLINE=False)}),
            self.assertRaisesRegex(SynthesisError, "separate process"),
        ):
            create_voxtream_backend(download=False)

    def test_cleanup_keeps_ascii_inside_russian_text(self):
        source = "Порядок сортировки не-ASCII символов."
        for cleanup in (True, False):
            with self.subTest(cleanup=cleanup):
                request = SpeechRequest("ascii", source, "ru", "female", cleanup)
                self.assertEqual(prepare_playback_groups(request), [source])

    def test_whole_text_keeps_selected_language_and_manual_stress(self):
        source = "Позвони́ и проверь не-ASCII символы."
        engine = VoXtreamEngine.__new__(VoXtreamEngine)
        engine._backend = Mock()
        engine._backend.generate_pcm.return_value = (b"audio",)
        path, encoding, cancel = Path("voice.flac"), object(), Event()
        with patch.object(engine, "_prompt", return_value=(path, encoding)):
            for language, expected in (("ru", "Позвон+и и проверь не-ASCII символы."), ("en", source)):
                with self.subTest(language=language):
                    frames = engine.iter_pcm(source, language, "female", cancel, speaking_rate=4.5)
                    self.assertEqual(list(frames), [b"audio"])
                    engine._backend.generate_pcm.assert_called_once_with(
                        path, encoding, expected, language, cancel, speaking_rate=4.5,
                    )
                    engine._backend.generate_pcm.reset_mock()

    def test_custom_voice_is_resolved_inside_the_configured_directory(self):
        with TemporaryDirectory() as directory:
            engine = VoXtreamEngine.__new__(VoXtreamEngine)
            engine._voices_dir = Path(directory)
            engine._prompt_key = engine._prompt_encoding = None
            engine._backend = Mock(voices={})
            path = engine._voices_dir / "sample.mp3"
            path.write_bytes(b"fixture")
            expected = (path, engine._backend.encode_prompt.return_value)
            self.assertEqual(engine._prompt("sample.mp3"), expected)
            self.assertEqual(engine._prompt("sample.mp3"), expected)
            snapshot = engine._backend.validate_mp3.call_args.args[0]
            self.assertNotEqual(snapshot, path)
            self.assertFalse(snapshot.exists())
            engine._backend.encode_prompt.assert_called_once_with(snapshot)
            with self.assertRaisesRegex(SynthesisError, "MP3 filename"):
                engine._prompt("../sample.mp3")
            with self.assertRaisesRegex(SynthesisError, "MP3 filename"):
                engine._prompt(r"folder\sample.mp3")
            (engine._voices_dir / "folder.mp3").mkdir()
            for name in ("missing.mp3", "folder.mp3"):
                with self.subTest(name=name), self.assertRaisesRegex(SynthesisError, "Voice sample not found"):
                    engine._prompt(name)

    def test_espeak_homebrew_is_visible_to_a_macos_gui_process(self):
        gui_path = "/usr/bin:/bin:/usr/sbin:/sbin"

        def find(command, path=None):
            if command == "espeak-ng" and path == "/opt/homebrew/bin":
                return f"{path}/{command}"
            return None

        with patch("tts_core.synthesis.voxtream_bootstrap.sys.platform", "darwin"), patch.dict(os.environ, PATH=gui_path):
            with patch("tts_core.synthesis.voxtream_bootstrap.which", side_effect=find):
                _ensure_espeak()
            self.assertEqual(os.environ["PATH"], os.pathsep.join((gui_path, "/opt/homebrew/bin")))

    def test_missing_espeak_has_an_actionable_error(self):
        with (
            patch("tts_core.synthesis.voxtream_bootstrap.sys.platform", "darwin"),
            patch("tts_core.synthesis.voxtream_bootstrap.which", return_value=None),
            self.assertRaisesRegex(SynthesisError, "brew install espeak-ng"),
        ):
            _ensure_espeak()
