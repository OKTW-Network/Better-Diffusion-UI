"""A1111 prompt syntax: (text) x1.1, [text] /1.1, (text:1.3), \\( \\) \\[ \\] escapes, and BREAK."""

from __future__ import annotations

import re

Chunk = list[tuple[str, float]]

_TOKEN = re.compile(
    r"\\(?P<escape>[()\[\]\\])"
    r"|:\s*(?P<weight>[+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*\)"
    r"|\s*(?<!\w)BREAK(?!\w)\s*(?P<brk>)"
    r"|(?P<open>[(\[])"
    r"|(?P<close>[)\]])"
    r"|[^\\()\[\]:\sB]+|(?s:.)"
)


def parse(text: str) -> list[Chunk]:
    """Weighted pieces of each BREAK-separated chunk; never empty, though a chunk may be."""
    pieces: list[list] = []  # [text, weight]
    breaks: list[int] = []
    opened: dict[str, list[int]] = {"(": [], "[": []}

    def scale(start: int, factor: float) -> None:
        for piece in pieces[start:]:
            piece[1] *= factor

    for m in _TOKEN.finditer(text):
        round_open = opened["("]
        if m["weight"] is not None and round_open:
            scale(round_open.pop(), float(m["weight"]))
        elif m["brk"] is not None:
            breaks.append(len(pieces))
        elif m["open"]:
            opened[m["open"]].append(len(pieces))
        elif m["close"] == ")" and round_open:
            scale(round_open.pop(), 1.1)
        elif m["close"] == "]" and opened["["]:
            scale(opened["["].pop(), 1 / 1.1)
        else:  # also a closer or weight with nothing open, kept as text
            pieces.append([m["escape"] or m[0], 1.0])
    for start in opened["("]:
        scale(start, 1.1)
    for start in opened["["]:
        scale(start, 1 / 1.1)

    chunks: list[Chunk] = []
    for start, end in zip([0, *breaks], [*breaks, len(pieces)], strict=True):
        chunk: Chunk = []
        for piece, weight in pieces[start:end]:
            if chunk and chunk[-1][1] == weight:
                chunk[-1] = (chunk[-1][0] + piece, weight)
            else:
                chunk.append((piece, weight))
        if chunk:
            chunks.append(chunk)
    return chunks or [[]]


def chunks_of(text: str, enabled: bool | None) -> list[Chunk]:
    return parse(text) if enabled else [[(text, 1.0)]]


def plain_text(chunks: list[Chunk]) -> str:
    """The prompt without its syntax, for encoders that take no weights."""
    return " ".join("".join(piece for piece, _ in chunk) for chunk in chunks)
