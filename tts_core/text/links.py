from .. import const


class MarkdownLinks:
    """Index balanced delimiters once so incomplete links cannot trigger repeated scans."""

    def __init__(self, source: str) -> None:
        self._source = source
        self._ends: dict[int, int] = {}
        self._code = {match.start(): match.end() for match in const.INLINE_CODE_PATTERN.finditer(source)}
        stacks: dict[str, list[int]] = {"]": [], ")": []}
        i = 0
        while i < len(source):
            ch = source[i]
            if i in self._code:
                i = self._code[i]
                continue
            if ch == "\\":
                i += 2
                continue
            if ch in "[(":
                stacks["]" if ch == "[" else ")"].append(i)
            elif stack := stacks.get(ch):
                self._ends[stack.pop()] = i
            i += 1

    def plain_text(self) -> str:
        source = self._source
        output: list[str] = []
        targets: dict[int, int] = {}
        i = 0
        while i < len(source):
            if i in targets:
                i = targets[i]
                continue
            if i in self._code or source[i] == "\\":
                end = self._code.get(i, i + 2)
                output.append(source[i:end])
                i = end
                continue
            opening = i + int(source.startswith("![", i))
            end = self._ends.get(opening)
            if source[opening] == "[" and end is not None:
                if source.startswith("[[", opening) and self._ends.get(opening + 1) == end - 1:
                    label, pipe, alias = source[opening + 2:end - 1].partition("|")
                    output.append(alias if pipe else (" " if opening != i else label))
                    i = end + 1
                    continue
                target = self._ends.get(end + 1)
                if target is not None and source[end + 1] == "(":
                    targets[end] = target + 1
                    i = opening + 1
                    continue
            output.append(source[i])
            i += 1
        return "".join(output)
