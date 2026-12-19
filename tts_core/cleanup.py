import re

_INVISIBLE = re.compile(r"[\u200B-\u200D\uFEFF\uE000-\uF8FF\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]")
_INLINE_CODE = re.compile(r"`([^`\r\n]+)`")
_EMPHASIS = re.compile(r"(?<![\w*])(\*{1,2})(?![\s*])([^*]*?)(?<!\s)\1(?![\w*])")


def _link_delimiters(source: str, code: dict[int, int]) -> dict[int, int]:
    """Index balanced delimiters once to avoid rescanning incomplete links."""
    ends: dict[int, int] = {}
    stacks: dict[str, list[int]] = {"]": [], ")": []}
    index = 0
    while index < len(source):
        character = source[index]
        if index in code:
            index = code[index]
            continue
        if character == "\\":
            index += 2
            continue
        if character == "[":
            stacks["]"].append(index)
        elif character == "(":
            stacks[")"].append(index)
        elif stack := stacks.get(character):
            ends[stack.pop()] = index
        index += 1
    return ends


def _strip_links(source: str) -> str:
    code = {match.start(): match.end() for match in _INLINE_CODE.finditer(source)}
    ends = _link_delimiters(source, code)
    output: list[str] = []
    targets: dict[int, int] = {}
    index = 0
    while index < len(source):
        if index in targets:
            index = targets[index]
            continue
        if index in code or source[index] == "\\":
            end = code.get(index, index + 2)
            output.append(source[index:end])
            index = end
            continue
        opening = index + int(source.startswith("![", index))
        end = ends.get(opening)
        if source[opening] == "[" and end is not None:
            if source.startswith("[[", opening) and ends.get(opening + 1) == end - 1:
                label, pipe, alias = source[opening + 2:end - 1].partition("|")
                output.append(alias if pipe else (" " if opening != index else label))
                index = end + 1
                continue
            target = ends.get(end + 1)
            if target is not None and source[end + 1] == "(":
                targets[end] = target + 1
                index = opening + 1
                continue
        output.append(source[index])
        index += 1
    return "".join(output)


def prepare_text_for_tts(source: str) -> str:
    text = _INVISIBLE.sub("", source)
    text = normalize_line_break_hyphenation(text)
    text = strip_markdown(text)
    return re.sub(r"\s+", " ", text.replace("\u00ad", "")).strip()


def strip_markdown(source: str) -> str:
    text = source.replace("\r\n", "\n")
    text = re.sub(r"```[\s\S]*?```", " ", text)
    text = re.sub(r"~~~[\s\S]*?~~~", " ", text)
    if "[" in text and "]" in text:
        text = _strip_links(text)
    return "\n".join(_clean_line(line) for line in text.splitlines())


def _clean_line(line: str) -> str:
    line = line.strip()
    if not line or re.fullmatch(r"[-:| \t]{3,}|\*{3,}|_{3,}", line):
        return ""
    line = re.sub(r"^>\s*", "", line)
    line = re.sub(r"^#{1,6}\s+", "", line)
    line = re.sub(r"^[-*+]\s+(?:\[.\]\s+)?", "", line)
    line = re.sub(r"^(?:\d{1,3}\.|\d{1,9}\))\s+", "", line)
    parts = _INLINE_CODE.split(line)
    for index in range(0, len(parts), 2):
        part = parts[index].replace("|", " ")
        part = _EMPHASIS.sub(r"\2", part)
        part = re.sub(r"(?<!\w)(__?)(?!\s)(.+?)(?<!\s)\1(?!\w)", r"\2", part)
        parts[index] = re.sub(r"~~(.*?)~~", r"\1", part)
    return "".join(parts)


def normalize_line_break_hyphenation(source: str) -> str:
    return re.sub(
        r"(?<=[A-Za-zА-Яа-яЁё])[-\u00ad][^\S\r\n\u2028\u2029]*\r?\n[^\S\r\n\u2028\u2029]*(?=[a-zа-яё])",
        "",
        source,
    )
