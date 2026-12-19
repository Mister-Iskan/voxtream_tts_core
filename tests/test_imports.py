import subprocess
import sys
from unittest import TestCase
from unittest.mock import patch

from tts_core.runner import run_bridge


class OptionalImportTests(TestCase):
    def test_runner_does_not_load_protocol_for_help(self):
        subprocess.run(
            [sys.executable, "-c", "import sys, tts_core.runner; assert 'tts_core.protocol' not in sys.modules"],
            check=True, timeout=5,
        )

    def test_missing_pydantic_is_reported_on_stderr(self):
        result = subprocess.run(
            [sys.executable, "-c", "import sys; sys.modules['pydantic'] = None; "
             "from tts_core.runner import run_bridge; raise SystemExit(run_bridge())"],
            stdin=subprocess.DEVNULL, capture_output=True, timeout=5,
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn(b"Pydantic is required", result.stderr)
        self.assertEqual(result.stdout, b"")

    def test_propagates_other_import_errors(self):
        with patch.dict(sys.modules, {"tts_core.bridge": None}), self.assertRaises(ModuleNotFoundError):
            run_bridge()
