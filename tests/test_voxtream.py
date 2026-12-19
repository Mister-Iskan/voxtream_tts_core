import os
import sys
from unittest import TestCase
from unittest.mock import Mock, patch

from tts_core import const
from tts_core.protocol import SpeakParams
from tts_core.runtime import VoXtreamAPI
from tts_core.synthesis import SynthesisError
from tts_core.synthesis.voxtream_bootstrap import (
    _ensure_espeak,
    create_voxtream_wrapper,
    prepare_assets,
)


class VoXtreamBootstrapTests(TestCase):
    def test_prepare_uses_catalog_unless_languages_are_selected(self):
        for selected, expected in ((None, tuple(const.LANGUAGES)), (["ar", "de"], ("ar", "de"))):
            with self.subTest(selected=selected), patch(
                "tts_core.synthesis.voxtream_bootstrap.create_voxtream_wrapper"
            ) as engine:
                engine.return_value.iter_pcm.return_value = ()
                self.assertEqual(prepare_assets(languages=selected), expected)
                engine.assert_called_once_with(voices_dir=const.DEFAULT_VOICES_DIR, download=True)
                calls = engine.return_value.iter_pcm.call_args_list
                self.assertEqual([call.args[:2] for call in calls], [
                    (const.LANGUAGES[language]["sample"], language) for language in expected
                ])

    def test_startup_sets_environment_before_importing_backend(self):
        backend_module = Mock()
        for download, offline in ((False, "1"), (True, "0")):
            def load_backend(expected_offline=offline):
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "-1")
                self.assertEqual(os.environ["HF_HUB_OFFLINE"], expected_offline)
                self.assertEqual(os.environ["HF_HUB_DISABLE_TELEMETRY"], "1")
                return backend_module

            with (
                self.subTest(download=download),
                patch.dict(os.environ, {"HF_HUB_OFFLINE": "unexpected"}),
                patch.dict(sys.modules, {"huggingface_hub.constants": None}),
                patch("tts_core.synthesis.voxtream_bootstrap._ensure_espeak"),
                patch("tts_core.synthesis.voxtream_bootstrap.import_backend", side_effect=load_backend),
            ):
                self.assertIs(create_voxtream_wrapper(download=download), backend_module.VoXtreamWrapper.return_value)
                backend_module.VoXtreamWrapper.assert_called_once_with(
                    voices_dir=const.DEFAULT_VOICES_DIR, download=download, language=None,
                )
                backend_module.reset_mock()

    def test_conflicting_preloaded_hub_requires_process_isolation(self):
        with (
            patch.dict(sys.modules, {"huggingface_hub.constants": Mock(HF_HUB_OFFLINE=False)}),
            self.assertRaisesRegex(SynthesisError, "separate process"),
        ):
            create_voxtream_wrapper(download=False)

    def test_cleanup_keeps_ascii_inside_russian_text(self):
        source = "Порядок сортировки не-ASCII символов."
        for cleanup in (True, False):
            with self.subTest(cleanup=cleanup):
                request = SpeakParams(text=source, language="ru", voice="female", cleanup=cleanup)
                self.assertEqual(VoXtreamAPI.prepare_playback_groups(request), [source])

    def test_missing_language_is_rejected_before_model_load(self):
        with patch("tts_core.synthesis.voxtream_bootstrap.create_voxtream_wrapper") as factory:
            from tts_core.runner import main

            with patch.object(sys, "argv", ["tts-core", "--prepare", "--language", "bad"]), patch("sys.stderr"):
                with self.assertRaises(SystemExit) as raised:
                    main()
            self.assertEqual(raised.exception.code, 2)
            factory.assert_not_called()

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
