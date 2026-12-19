from unittest import TestCase

from tts_core.cleanup import prepare_text_for_tts


class CleanupTests(TestCase):
    def test_multiplication_and_emphasis_keep_their_meaning(self):
        for expression in ("2*3*4 = 24", "2 * 3 * 4", "2 * 3 и 4 * 5", "2*10"):
            with self.subTest(expression=expression):
                source = f"**Пример**: {expression}, затем *проверка*."
                self.assertEqual(prepare_text_for_tts(source), f"Пример: {expression}, затем проверка.")

    def test_wrapped_pdf_words_and_paragraphs(self):
        for space in (" ", "\t", "\u00a0", "\u2009", "\u202f"):
            for hyphen in ("-", "\u00ad"):
                with self.subTest(space=space, hyphen=hyphen):
                    text = f"длин{hyphen}{space}\r\n{space}ное предло{hyphen}\nжение"
                    self.assertEqual(prepare_text_for_tts(text), "длинное предложение")
                    text = f"слово{hyphen}\n{space}\nновое"
                    self.assertEqual(prepare_text_for_tts(text).split()[-1], "новое")

    def test_markdown_blocks_are_not_word_continuations(self):
        for marker in ("- ", "* [x] ", "1. ", "2) ", "> ", "### "):
            for boundary in ("\n", "\n\n"):
                with self.subTest(marker=marker, boundary=boundary):
                    self.assertEqual(prepare_text_for_tts(f"слово-{boundary}{marker}новое"), "слово- новое")
                    self.assertEqual(prepare_text_for_tts(f"слово\u00ad{boundary}{marker}новое"), "слово новое")

    def test_inline_code_identifiers_and_emphasis(self):
        source = "Вызов `get_user_by_id`, my_user_name, `__init__`, a__b__c и **_важный_** _текст_."
        expected = "Вызов get_user_by_id, my_user_name, __init__, a__b__c и важный текст."
        self.assertEqual(prepare_text_for_tts(source), expected)

    def test_links_inside_inline_code_are_kept_verbatim(self):
        source = "Пример `items[0](call)`, `[[literal|label]]` и [`read()`](page)."
        expected = "Пример items[0](call), [[literal|label]] и read()."
        self.assertEqual(prepare_text_for_tts(source), expected)

    def test_unclosed_brackets_are_kept_as_text(self):
        source = "[" * 24000
        self.assertEqual(prepare_text_for_tts(source), source)

    def test_headings_lists_and_table_separators(self):
        source = "## Год\n2026. Событие\n1. **Первая**\n2) _Вторая_\n| --- | :---: |\n| 19 | 429 |\n***\nКонец"
        self.assertEqual(prepare_text_for_tts(source), "Год 2026. Событие Первая Вторая 19 429 Конец")

    def test_large_indentation_is_not_a_table(self):
        source = "Начало.\n" + " " * 23000 + "Конец."
        self.assertEqual(prepare_text_for_tts(source), "Начало. Конец.")

    def test_links_keep_labels_and_hide_balanced_targets(self):
        for source, expected in (
            ("[строка](https://example.test/a?param=(x)&rest=1)", "строка"),
            (r"[label](a\)b)", "label"),
            ("[a [b] c](url)", "a [b] c"),
            ("[![alt](image)](site)", "alt"),
            ("[[file|Shown]] ![[hidden]] ![[image|alt]]", "Shown alt"),
            ("[incomplete](here", "[incomplete](here"),
            ("[](" + "[" * 1000 + ")a", "a"),
            ("северо-\nзападный", "северозападный"),
        ):
            with self.subTest(source=source[:24]):
                self.assertEqual(prepare_text_for_tts(source), expected)
