import re

from .. import const
from .links import MarkdownLinks


def prepare_text_for_tts(source: str) -> str:
    text = const.INVISIBLE_CHARACTER_PATTERN.sub("", source)
    text = normalize_line_break_hyphenation(text)
    text = strip_markdown(text)
    return re.sub(r"\s+", " ", text.replace("\u00ad", "")).strip()


def strip_markdown(source: str) -> str:
    text = source.replace("\r\n", "\n")
    text = re.sub(r"```[\s\S]*?```", " ", text)
    text = re.sub(r"~~~[\s\S]*?~~~", " ", text)
    if "[" in text and "]" in text:
        text = MarkdownLinks(text).plain_text()
    return "\n".join(_clean_line(line) for line in text.splitlines())


def _clean_line(line: str) -> str:
    line = line.strip()
    if not line or re.fullmatch(r"[-:| \t]{3,}|\*{3,}|_{3,}", line):
        return ""
    line = re.sub(r"^>\s*", "", line)
    line = re.sub(r"^#{1,6}\s+", "", line)
    line = re.sub(r"^[-*+]\s+(?:\[.\]\s+)?", "", line)
    line = re.sub(r"^(?:\d{1,3}\.|\d{1,9}\))\s+", "", line)
    parts = const.INLINE_CODE_PATTERN.split(line)
    for index in range(0, len(parts), 2):
        part = parts[index].replace("|", " ")
        part = re.sub(r"(\*\*?)(.*?)\1", r"\2", part)
        part = re.sub(r"(?<!\w)(__?)(?!\s)(.+?)(?<!\s)\1(?!\w)", r"\2", part)
        parts[index] = re.sub(r"~~(.*?)~~", r"\1", part)
    return "".join(parts)


def normalize_line_break_hyphenation(source: str) -> str:
    return re.sub(
        r"(?<=[A-Za-zА-Яа-яЁё])[-\u00ad][^\S\r\n\u2028\u2029]*\r?\n[^\S\r\n\u2028\u2029]*(?=[a-zа-яё])",
        "",
        source,
    )
