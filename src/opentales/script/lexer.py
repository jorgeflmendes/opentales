from __future__ import annotations

import json
import re
from dataclasses import dataclass


class LexError(ValueError):
    def __init__(self, message: str, line: int, column: int):
        self.message = message
        self.line = line
        self.column = column
        super().__init__(f"{line}:{column}: {message}")


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    line: int
    column: int


LEX_PATTERN = re.compile(
    r"(?P<WHITESPACE>\s+)|"
    r"(?P<COMMENT>//[^\n]*)|"
    r'(?P<BLOCK_STRING>"""(.*?)""")|'
    r'(?P<STRING>"(?:\\.|[^"\\])*")|'
    r"(?P<BRACE>[{}])|"
    r'(?P<ATOM>(?:(?!\/\/)[^\s{}"])+)|'
    r"(?P<UNMATCHED>.)",
    re.DOTALL,
)


def tokenize(source: str) -> list[Token]:
    if source.startswith("\ufeff"):
        source = source[1:]
    tokens: list[Token] = []
    line = 1
    line_start = 0

    for match in LEX_PATTERN.finditer(source):
        kind = match.lastgroup
        value = match.group()
        column = match.start() - line_start + 1

        if kind == "UNMATCHED":
            if value == '"':
                if source.startswith('"""', match.start()):
                    raise LexError("unterminated block string", line, column)
                raise LexError("unterminated string", line, column)
            raise LexError(f"unexpected character {value!r}", line, column)

        if kind == "WHITESPACE" or kind == "COMMENT":
            newlines = value.count("\n")
            if newlines:
                line += newlines
                line_start = match.start() + value.rfind("\n") + 1
            continue

        elif kind == "BLOCK_STRING":
            start_line, start_column = line, column
            raw = value[3:-3]
            tokens.append(Token("STRING", raw, start_line, start_column))
            newlines = value.count("\n")
            if newlines:
                line += newlines
                line_start = match.start() + value.rfind("\n") + 1
            continue

        elif kind == "STRING":
            start_line, start_column = line, column
            try:
                parsed_value = json.loads(value)
            except json.JSONDecodeError as error:
                raise LexError("invalid string escape", start_line, start_column) from error
            tokens.append(Token("STRING", parsed_value, start_line, start_column))
            newlines = value.count("\n")
            if newlines:
                line += newlines
                line_start = match.start() + value.rfind("\n") + 1
            continue

        elif kind == "BRACE":
            tokens.append(Token(value, value, line, column))
            continue

        elif kind == "ATOM":
            tokens.append(Token("ATOM", value, line, column))
            continue

    tokens.append(Token("EOF", "", line, len(source) - line_start + 1))
    return tokens
