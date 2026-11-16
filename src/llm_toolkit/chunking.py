"""Text chunking for RAG: fixed-size, sentence-aware and recursive strategies.

The API is inspired by the splitters in LangChain / LlamaIndex (size + overlap,
separator hierarchy) but is an independent, dependency-free implementation.
All sizes are measured in characters.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

_SENTENCE_RE = re.compile(r"(?<=[.!?…])[\"')\]]*\s+(?=[\"'(\[]*[A-ZÇĞİÖŞÜ0-9])")
_DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", " ")


@dataclass(frozen=True)
class Chunk:
    """A piece of text with its position in the source document."""

    text: str
    start: int  # character offset in the original text
    index: int  # running chunk number

    @property
    def end(self) -> int:
        return self.start + len(self.text)


def _check(chunk_size: int, overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")


def _number(pieces: list[tuple[str, int]]) -> list[Chunk]:
    return [Chunk(t, s, i) for i, (t, s) in enumerate(pieces)]


def chunk_fixed(text: str, chunk_size: int = 800, overlap: int = 100) -> list[Chunk]:
    """Slide a window of ``chunk_size`` characters, stepping ``chunk_size - overlap``."""
    _check(chunk_size, overlap)
    step = chunk_size - overlap
    pieces: list[tuple[str, int]] = []
    pos = 0
    while pos < len(text):
        piece = text[pos : pos + chunk_size]
        if piece.strip():
            pieces.append((piece, pos))
        if pos + chunk_size >= len(text):
            break
        pos += step
    return _number(pieces)


def split_sentences(text: str) -> list[tuple[str, int]]:
    """Split into (sentence, offset) pairs; paragraphs always end a sentence."""
    out: list[tuple[str, int]] = []
    for para in re.finditer(r"[^\n]+(?:\n(?!\n)[^\n]+)*", text):
        base, block = para.start(), para.group()
        last = 0
        for m in _SENTENCE_RE.finditer(block):
            out.append((block[last : m.start() + len(m.group().rstrip())], base + last))
            last = m.end()
        out.append((block[last:], base + last))
    return [(s, o) for s, o in out if s.strip()]


def chunk_sentences(text: str, chunk_size: int = 800, overlap: int = 1) -> list[Chunk]:
    """Pack whole sentences into chunks of at most ``chunk_size`` characters.

    ``overlap`` is the number of trailing *sentences* repeated at the start of
    the next chunk. A single sentence longer than ``chunk_size`` is hard-split.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")

    sentences: list[tuple[str, int]] = []
    for sent, off in split_sentences(text):
        if len(sent) <= chunk_size:
            sentences.append((sent, off))
        else:
            sentences += [(c.text, off + c.start) for c in chunk_fixed(sent, chunk_size, 0)]

    pieces: list[tuple[str, int]] = []
    cur: list[tuple[str, int]] = []

    def flush() -> None:
        start = cur[0][1]
        end = cur[-1][1] + len(cur[-1][0])
        pieces.append((text[start:end], start))

    for sent in sentences:
        size = (sent[1] + len(sent[0])) - cur[0][1] if cur else len(sent[0])
        if cur and size > chunk_size:
            flush()
            cur = cur[-overlap:] if overlap else []
            # overlap sentences must still leave room for the new one
            while cur and sent[1] + len(sent[0]) - cur[0][1] > chunk_size:
                cur.pop(0)
        cur.append(sent)
    if cur and (not pieces or cur[-1][1] + len(cur[-1][0]) > pieces[-1][1] + len(pieces[-1][0])):
        flush()
    return _number(pieces)


def chunk_recursive(
    text: str,
    chunk_size: int = 800,
    separators: tuple[str, ...] = _DEFAULT_SEPARATORS,
) -> list[Chunk]:
    """Split on the coarsest separator first (paragraphs, lines, sentences, words),
    then merge neighbouring parts back together up to ``chunk_size``."""
    _check(chunk_size, 0)

    def split(span: tuple[int, int], seps: tuple[str, ...]) -> list[tuple[int, int]]:
        s, e = span
        if e - s <= chunk_size:
            return [span]
        if not seps:
            return [(p, min(p + chunk_size, e)) for p in range(s, e, chunk_size)]
        sep, rest = seps[0], seps[1:]
        parts: list[tuple[int, int]] = []
        pos = s
        while pos < e:
            i = text.find(sep, pos, e)
            nxt = e if i < 0 else i + len(sep)
            parts.append((pos, nxt))
            pos = nxt
        if len(parts) == 1:
            return split(span, rest)
        out: list[tuple[int, int]] = []
        for p in parts:
            out += split(p, rest)
        return out

    merged: list[tuple[int, int]] = []
    for s, e in split((0, len(text)), tuple(separators)):
        if merged and e - merged[-1][0] <= chunk_size:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return _number([(text[s:e], s) for s, e in merged if text[s:e].strip()])


STRATEGIES: dict[str, Callable[..., list[Chunk]]] = {
    "fixed": chunk_fixed,
    "sentence": chunk_sentences,
    "recursive": chunk_recursive,
}


def chunk_text(text: str, strategy: str = "recursive", **kwargs) -> list[Chunk]:
    """Dispatch to a named strategy (``fixed``, ``sentence`` or ``recursive``)."""
    try:
        fn = STRATEGIES[strategy]
    except KeyError:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {sorted(STRATEGIES)}") from None
    return fn(text, **kwargs)
