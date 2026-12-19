import json
from unittest import TestCase
from unittest.mock import Mock

from pydantic import BaseModel

from tts_core import const
from tts_core.bridge import Bridge
from tts_core.protocol import CancelCommand, ConsumedCommand, SkipCommand, SpeakCommand, SpeakParams


class ProtocolTests(TestCase):
    def test_language_codes_match_the_catalog(self):
        params = {"voice": "male", "cleanup": False}
        message = {"action": "speak", "id": "language", "params": params}
        for language, entry in const.LANGUAGES.items():
            with self.subTest(language=language):
                params.update(language=language, text=entry["sample"])
                self.assertEqual(Bridge.parse_command(json.dumps(message).encode()).params.language, language)
        for value in ("xx", "auto", "es-MX", True, None):
            with self.subTest(language=value), self.assertRaisesRegex(ValueError, "params.language"):
                params["language"] = value
                Bridge.parse_command(json.dumps(message).encode())

    def test_jsonl_length_counts_whitespace(self):
        params = {"text": "а" + " " * 23999, "language": "ru", "voice": "male", "cleanup": True}
        command = {"action": "speak", "id": "test", "params": params}
        self.assertEqual(len(Bridge.parse_command(json.dumps(command).encode()).params.text), 24000)
        params["text"] += " "
        with self.assertRaises(ValueError):
            Bridge.parse_command(json.dumps(command).encode())

    def test_whole_text_request_validation(self):
        valid = {"action": "speak", "id": "doc", "params": {"text": "слово", "language": "ru", "voice": "male", "cleanup": True}}
        previous = Bridge.parse_command(json.dumps(valid).encode())
        self.assertEqual(previous.params.text, "слово")
        valid["params"]["advancedNumbers"] = True
        self.assertEqual(Bridge.parse_command(json.dumps(valid).encode()), previous)
        del valid["params"]["advancedNumbers"]
        valid["params"]["audioMode"] = "pcm"
        self.assertEqual(Bridge.parse_command(json.dumps(valid).encode()), previous)
        for audio_mode in ("wav", "mp3", None):
            valid["params"]["audioMode"] = audio_mode
            with self.subTest(audio_mode=audio_mode), self.assertRaises(ValueError):
                Bridge.parse_command(json.dumps(valid).encode())
        valid["params"]["audioMode"] = "pcm"
        valid["params"]["cleanup"] = 1
        with self.assertRaises(ValueError):
            Bridge.parse_command(json.dumps(valid).encode())

    def test_all_actions_have_typed_payloads(self):
        settings = {"language": "en", "voice": "male"}
        cases = (
            ("speak", {"params": {**settings, "text": "Hello", "cleanup": False}},
             SpeakCommand(id="doc", params=SpeakParams(**settings, text="Hello", cleanup=False))),
            ("consumed", {}, ConsumedCommand(id="doc")),
            ("cancel", {}, CancelCommand(id="doc")),
            ("skip", {"sentenceIndex": 0}, SkipCommand(id="doc", sentenceIndex=0)),
        )
        for action, payload, expected in cases:
            with self.subTest(action=action):
                line = json.dumps({"action": action, "id": "doc", **payload}).encode()
                command = Bridge.parse_command(line)
                self.assertIs(type(command), type(expected))
                self.assertEqual(command, expected)

    def test_parsed_commands_are_immutable_and_execute_on_the_api(self):
        params = {"text": "Test.", "language": "en", "voice": "male", "cleanup": True}
        for action in ("speak", "cancel", "skip", "consumed"):
            with self.subTest(action=action):
                api = Mock()
                line = json.dumps({"action": action, "id": "test", "params": params, "sentenceIndex": 3})
                command = Bridge.parse_command(line.encode())
                self.assertIsInstance(command, BaseModel)
                with self.assertRaises(ValueError):
                    command.request_id = "other"
                command.execute(api)
                args = {"speak": (getattr(command, "params", None),), "skip": (3,)}
                getattr(api, action).assert_called_once_with("test", *args.get(action, ()))
                self.assertEqual(len(api.mock_calls), 1)

    def test_skip_rejects_boolean_index(self):
        with self.assertRaises(ValueError):
            Bridge.parse_command(b'{"action":"skip","id":"doc","sentenceIndex":true}')

    def test_wire_aliases_and_unknown_fields_convert_to_commands(self):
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
        params = SpeakParams(text="Chapter one.", language="en", voice="male", cleanup=True, speakingRate=3.5)
        self.assertEqual(Bridge.parse_command(json.dumps(speak).encode()), SpeakCommand(id="chapter", params=params))
        skip_command = Bridge.parse_command(json.dumps(skip).encode())
        self.assertEqual(skip_command, SkipCommand(id="chapter", sentenceIndex=2))
        self.assertEqual(skip_command.group_index, 2)

    def test_unknown_action_is_rejected(self):
        for action in ("pause", None, True, 1, ["skip"], {"name": "skip"}):
            with self.subTest(action=action), self.assertRaisesRegex(ValueError, "union_tag_invalid"):
                Bridge.parse_command(json.dumps({"action": action, "id": "doc"}).encode())

    def test_speaking_rate_validation_and_default(self):
        params = {"text": "слово", "language": "ru", "voice": "male", "cleanup": True}
        command = {"action": "speak", "id": "tempo", "params": params}
        self.assertEqual(Bridge.parse_command(json.dumps(command).encode()).params.speaking_rate, 4.0)
        for rate in (2, 4.7, 6):
            params["speakingRate"] = rate
            self.assertEqual(Bridge.parse_command(json.dumps(command).encode()).params.speaking_rate, rate)
        for rate in (1.9, 6.1, True, "4", None, float("nan"), float("inf")):
            with self.subTest(rate=rate), self.assertRaisesRegex(ValueError, "params.speakingRate"):
                params["speakingRate"] = rate
                Bridge.parse_command(json.dumps(command).encode())
