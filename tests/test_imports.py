from unittest import TestCase
from unittest.mock import patch

from tts_core.imports import import_optional


class OptionalImportTests(TestCase):
    def test_allows_the_named_dependency_to_be_missing(self):
        error = ModuleNotFoundError(name="pydantic")
        with patch("tts_core.imports.import_module", side_effect=error):
            self.assertIsNone(import_optional(".protocol", package="tts_core", allow_missing="pydantic"))

    def test_propagates_other_import_errors(self):
        for error in (ModuleNotFoundError(name="pydantic_core"), ImportError("Invalid Pydantic installation")):
            with (
                self.subTest(error=error),
                patch("tts_core.imports.import_module", side_effect=error),
                self.assertRaises(type(error)),
            ):
                import_optional(".protocol", package="tts_core", allow_missing="pydantic")
