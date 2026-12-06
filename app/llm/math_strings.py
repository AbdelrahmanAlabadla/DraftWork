"""Conservative JSON/LaTeX handling shared by generation and repair agents."""
from __future__ import annotations

import re
from typing import Any

MATH_JSON_CONTRACT = r"""
Mathematical-output contract:
- Keep ordinary prose as prose; use LaTeX only for mathematical expressions.
- In raw JSON, JSON-escape every LaTeX backslash. For example emit
  "\\frac{1}{2}", "\\infty", and "\\leq" in the JSON source.
- Preserve the field's mathematical delimiters. Never ask the student to inspect
  a graph or exhibit that is not included in the generated question.
- Use the same JSON escaping for delimiters and commands: "\\[\\frac{1}{2}\\]"
  decodes to one backslash before each delimiter and before the command.
- For a Markdown pipe table, put the header, a separator row such as
  "| --- | --- |", and each data row on separate lines.
""".strip()


class MalformedMathStringError(ValueError):
    pass


_INVALID_JSON_LATEX = re.compile(
    r'(?<!\\)\\(infty|sqrt|leq|geq|neq|cdot|left|right|mathrm|mathbf|overline|vec|sum|int|end)(?=[^A-Za-z]|$)'
)


def repair_raw_json_latex_escapes(raw: str) -> str:
    """Double only unmistakable LaTeX slashes that JSON cannot legally parse."""
    return _INVALID_JSON_LATEX.sub(r"\\\\\1", str(raw))


_OVERESCAPED_DELIMITERS = (
    (re.compile(r"(?<!\\)\\\\\[((?:(?!\\[\[\]]).)*?)(?<!\\)\\\\\]", re.DOTALL), r"\[", r"\]"),
    (re.compile(r"(?<!\\)\\\\\(((?:(?!\\[()]).)*?)(?<!\\)\\\\\)", re.DOTALL), r"\(", r"\)"),
)


def normalize_math_delimiters(text: str) -> str:
    """Normalize paired, double-escaped delimiters without changing their TeX."""
    for pattern, opening, closing in _OVERESCAPED_DELIMITERS:
        text = pattern.sub(lambda match: opening + match[1] + closing, text)
    return text


_TABLE_LINE_BREAK = re.compile(r"\r\n|[\r\n]|(?<!\\)\\n(?![A-Za-z])")
_PIPE_ROW = re.compile(r"[ \t]*\|[^\r\n]*\|[ \t]*")
_PIPE_SEPARATOR = re.compile(r"[ \t]*\|(?:[ \t]*:?-{3,}:?[ \t]*\|)+[ \t]*")
_PIPE_DELIMITER = re.compile(r"(?<!\\)\|")
_CODE_SPAN = re.compile(r"(?P<fence>```+|~~~+).*?(?P=fence)|(?P<ticks>`+)[^\r\n]*?(?P=ticks)", re.DOTALL)


def normalize_escaped_markdown_tables(text: str) -> str:
    """Decode line breaks only around a complete Markdown pipe table."""
    if "\\n" not in text or "|" not in text:
        return text
    code = [match.span() for match in _CODE_SPAN.finditer(text)]
    breaks = [
        match for match in _TABLE_LINE_BREAK.finditer(text)
        if not any(left <= match.start() < right for left, right in code)
    ]
    starts = [0, *(boundary.end() for boundary in breaks)]
    stops = [*(boundary.start() for boundary in breaks), len(text)]
    segments = [text[start:stop] for start, stop in zip(starts, stops)]
    replacements = []
    for index in range(1, len(segments) - 1):
        if not _PIPE_SEPARATOR.fullmatch(segments[index]):
            continue
        header = segments[index - 1]
        if not _PIPE_ROW.fullmatch(header) or not _PIPE_ROW.fullmatch(segments[index + 1]):
            continue
        end = index + 1
        while end < len(segments) and _PIPE_ROW.fullmatch(segments[end]):
            end += 1
        first = index - 1
        while first and not segments[first - 1].strip():
            first -= 1
        last = end
        while last < len(segments) and not segments[last].strip():
            last += 1
        escaped = [
            boundary.start() for boundary in breaks[max(0, first - 1):last]
            if boundary.group() == r"\n"
        ]
        if not escaped:
            continue
        width = segments[index].count("|")
        if any(len(_PIPE_DELIMITER.findall(row)) != width for row in segments[index - 1:end]):
            raise MalformedMathStringError("escaped Markdown table has inconsistent columns")
        replacements.extend(escaped)
    for position in sorted(set(replacements), reverse=True):
        text = text[:position] + "\n" + text[position + 2:]
    return text


def sanitize_math_string(value: str) -> str:
    """Recover unmistakable parsed escape damage; reject other C0 controls."""
    text = str(value)
    text = text.replace("\f" + "rac", r"\frac")
    text = text.replace("\b" + "egin", r"\begin")
    text = text.replace("\t" + "ext{", r"\text{")
    text = text.replace("\t" + "imes", r"\times")
    text = re.sub(r"(?<!\\)\binfty\b", r"\\infty", text)
    unsafe = [c for c in text if ord(c) < 32 and c not in "\n\r\t"]
    if unsafe:
        points = ", ".join(f"U+{ord(c):04X}" for c in sorted(set(unsafe)))
        raise MalformedMathStringError(f"unsafe control character(s): {points}")
    return normalize_escaped_markdown_tables(normalize_math_delimiters(text))


def sanitize_math_strings(value: Any) -> Any:
    if isinstance(value, str):
        return sanitize_math_string(value)
    if isinstance(value, list):
        return [sanitize_math_strings(item) for item in value]
    if isinstance(value, tuple):
        return tuple(sanitize_math_strings(item) for item in value)
    if isinstance(value, dict):
        return {key: sanitize_math_strings(item) for key, item in value.items()}
    return value
