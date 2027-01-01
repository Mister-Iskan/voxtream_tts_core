import os
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from tts_core.synthesis.cpu import CpuTuner, Profile, cache_file
from tts_core.synthesis.voxtream_bootstrap import _configure_environment


class CpuTests(TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"VOXTREAM_PROMPT_CACHE": directory}))
        self.changes = []

    def tune(self, times):
        tuner = CpuTuner(4, 8, self.changes.append, enabled=True)
        for _ in range(80):
            if not tuner.tuning:
                break
            tuner.observe(times.get(tuner.profile, 0.1))
        self.assertFalse(tuner.tuning)
        return tuner.profile

    def test_independent_threads_and_cached_selection(self):
        better = Profile(2, 4)
        self.assertEqual(self.tune({better: 0.065}), better)
        self.changes.clear()
        cached = CpuTuner(4, 8, self.changes.append, enabled=True)
        self.assertFalse(cached.tuning)
        self.assertEqual(self.changes, [better])

    def test_marginal_gain_does_not_change_default(self):
        self.assertEqual(self.tune({Profile(1, 4): 0.096}), Profile(4, 4))

    def test_fast_machine_skips_trials_and_ignores_invalid_cache(self):
        cache_file(8).write_bytes(bytes([255, 255]))
        self.assertEqual(self.tune({Profile(4, 4): 0.04}), Profile(4, 4))
        self.assertEqual(self.changes, [])

    def test_frames_ignore_delay_before_next_frame_and_stop_on_cancel(self):
        tuner = CpuTuner(4, 8, self.changes.append, enabled=True)
        cancel = Event()
        with (
            patch("tts_core.synthesis.cpu.perf_counter", side_effect=[0, 3, 10, 10.25]),
            patch.object(tuner, "observe") as observe,
        ):
            frames = tuner.frames(iter([1, 2, 3]), cancel)
            self.assertEqual(next(frames), 1)
            self.assertEqual(next(frames), 2)
            cancel.set()
            self.assertEqual(list(frames), [])
            observe.assert_called_once_with(0.25)

    def test_openmp_defaults_respect_explicit_environment(self):
        with patch("sys.platform", "win32"), patch("tts_core.synthesis.voxtream_bootstrap._ensure_espeak"):
            os.environ.pop("OMP_WAIT_POLICY", None)
            os.environ.pop("KMP_BLOCKTIME", None)
            _configure_environment(False)
            self.assertEqual(os.environ["OMP_WAIT_POLICY"], "PASSIVE")
            self.assertEqual(os.environ["KMP_BLOCKTIME"], "0")
            os.environ["KMP_BLOCKTIME"] = "10"
            _configure_environment(False)
            self.assertEqual(os.environ["KMP_BLOCKTIME"], "10")
