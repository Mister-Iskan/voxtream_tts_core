from unittest import TestCase

from tts_core.synthesis import SynthesisError
from tts_core.synthesis.chunker import TextChunker


class UtteranceSplitTests(TestCase):
    def test_prefers_nearby_punctuation_and_keeps_closing_quote(self):
        left = 'Start with the opening words."'
        right = "Keep the rest of the phrase together."
        self.assertEqual(TextChunker.split_model_utterance(f"{left} {right}"), (left, right))

    def test_falls_back_to_word_boundary_when_punctuation_is_far(self):
        left = "Hi. The brown fox"
        right = "jumps over the dog."
        self.assertEqual(TextChunker.split_model_utterance(f"{left} {right}"), (left, right))

    def test_splits_asian_sentence_punctuation_without_spaces(self):
        left, right = "「もうすぐ到着します。」", "次は駅で会いましょう。"
        self.assertEqual(TextChunker.split_model_utterance(left + right), (left, right))

    def test_outer_whitespace_does_not_make_a_word_splittable(self):
        with self.assertRaisesRegex(SynthesisError, "phoneme budget"):
            TextChunker.split_model_utterance("  extraordinary  ")
