import json
from unittest import TestCase

from tts_core.dto.commands import ControlCommand, SkipCommand
from tts_core.dto.requests import SpeechRequest
from tts_core.protocol import parse_command

from tts_core import const


class ProtocolTests(TestCase):
    def test_language_codes_match_the_catalog(self):
        params = {"voice": "male", "cleanup": False}
        message = {"action": "speak", "id": "language", "params": params}
        for language, entry in const.LANGUAGES.items():
            with self.subTest(language=language):
                params.update(language=language, text=entry["sample"])
                self.assertEqual(parse_command(json.dumps(message).encode()).language, language)
        for value in ("xx", "auto", "es-MX", True, None):
            with self.subTest(language=value), self.assertRaisesRegex(ValueError, "Unsupported VoXtream3 language code"):
                params["language"] = value
                parse_command(json.dumps(message).encode())

    def test_jsonl_length_counts_whitespace(self):
        params = {"text": "а" + " " * 23999, "language": "ru", "voice": "male", "cleanup": True}
        command = {"action": "speak", "id": "test", "params": params}
        self.assertEqual(len(parse_command(json.dumps(command).encode()).text), 24000)
        params["text"] += " "
        with self.assertRaises(ValueError):
            parse_command(json.dumps(command).encode())

    def test_whole_text_request_validation(self):
        valid = {"action": "speak", "id": "doc", "params": {"text": "слово", "language": "ru", "voice": "male", "cleanup": True}}
        previous = parse_command(json.dumps(valid).encode())
        self.assertEqual(previous.text, "слово")
        valid["params"]["advancedNumbers"] = True
        self.assertEqual(parse_command(json.dumps(valid).encode()), previous)
        del valid["params"]["advancedNumbers"]
        valid["params"]["audioMode"] = "pcm"
        self.assertEqual(parse_command(json.dumps(valid).encode()), previous)
        for audio_mode in ("wav", "mp3", None):
            valid["params"]["audioMode"] = audio_mode
            with self.subTest(audio_mode=audio_mode), self.assertRaises(ValueError):
                parse_command(json.dumps(valid).encode())
        valid["params"]["audioMode"] = "pcm"
        valid["params"]["cleanup"] = 1
        with self.assertRaises(ValueError):
            parse_command(json.dumps(valid).encode())

    def test_all_actions_have_typed_payloads(self):
        settings = {"language": "en", "voice": "male"}
        cases = (
            ("speak", {"params": {**settings, "text": "Hello", "cleanup": False}},
             SpeechRequest("doc", "Hello", "en", "male", False)),
            ("consumed", {}, ControlCommand("consumed", "doc")),
            ("cancel", {}, ControlCommand("cancel", "doc")),
            ("skip", {"sentenceIndex": 0}, SkipCommand("doc", 0)),
        )
        for action, payload, expected in cases:
            with self.subTest(action=action):
                line = json.dumps({"action": action, "id": "doc", **payload}).encode()
                command = parse_command(line)
                self.assertIs(type(command), type(expected))
                self.assertEqual(command, expected)

    def test_skip_rejects_boolean_index(self):
        with self.assertRaises(ValueError):
            parse_command(b'{"action":"skip","id":"doc","sentenceIndex":true}')

    def test_wire_aliases_and_unknown_fields_convert_to_runtime_dtos(self):
        speak = {
            "action": "speak",
            "id": "chapter",
            "unused": "ignored",
            "params": {
                "text": "Chapter one.", "language": "en", "voice": "male", "cleanup": True,
                "speakingRate": 3.5, "audioMode": "pcm", "advancedNumbers": True,
            },
        }
        skip = {"action": "skip", "id": "chapter", "sentenceIndex": 2, "unused": True}
        self.assertEqual(parse_command(json.dumps(speak).encode()),
                         SpeechRequest("chapter", "Chapter one.", "en", "male", True, 3.5))
        skip_command = parse_command(json.dumps(skip).encode())
        self.assertEqual(skip_command, SkipCommand("chapter", 2))
        self.assertEqual(skip_command.group_index, 2)

    def test_unknown_action_has_consistent_error(self):
        for action in ("pause", None, True, 1, ["skip"], {"name": "skip"}):
            with self.subTest(action=action), self.assertRaisesRegex(ValueError, "Unknown command"):
                parse_command(json.dumps({"action": action, "id": "doc"}).encode())

    def test_speaking_rate_validation_and_default(self):
        params = {"text": "слово", "language": "ru", "voice": "male", "cleanup": True}
        command = {"action": "speak", "id": "tempo", "params": params}
        self.assertEqual(parse_command(json.dumps(command).encode()).speaking_rate, 4.0)
        for rate in (2, 4.7, 6):
            params["speakingRate"] = rate
            self.assertEqual(parse_command(json.dumps(command).encode()).speaking_rate, rate)
        for rate in (1.9, 6.1, True, "4", None, float("nan"), float("inf")):
            with self.subTest(rate=rate), self.assertRaisesRegex(ValueError, "Speaking rate"):
                params["speakingRate"] = rate
                parse_command(json.dumps(command).encode())
