import pytest

from llm_toolkit.chunking import (
    chunk_fixed,
    chunk_recursive,
    chunk_sentences,
    chunk_text,
    split_sentences,
)

TEXT = (
    "Dr. Ada wrote code. It worked well! Did it scale? Yes, it did.\n\n"
    "Second paragraph here. It has two sentences.\n"
    "A wrapped line continues. Final one."
)


def test_fixed_overlap_and_offsets():
    text = "abcdefghij" * 10
    chunks = chunk_fixed(text, 30, 10)
    assert chunks[0].text == text[:30]
    assert chunks[1].start == 20
    assert all(text[c.start : c.end] == c.text for c in chunks)
    assert chunks[-1].end == len(text)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_fixed_validation_and_empty():
    assert chunk_fixed("   ", 10, 0) == []
    with pytest.raises(ValueError):
        chunk_fixed("x", 10, 10)
    with pytest.raises(ValueError):
        chunk_fixed("x", 0, 0)


def test_split_sentences_keeps_offsets():
    sents = split_sentences(TEXT)
    assert all(TEXT[o : o + len(s)] == s for s, o in sents)
    assert "It worked well!" in [s for s, _ in sents]
    assert any(s.startswith("Second paragraph") for s, _ in sents)


def test_sentence_chunks_respect_size_and_boundaries():
    chunks = chunk_sentences(TEXT, 60, overlap=0)
    assert len(chunks) > 1
    assert all(len(c.text) <= 60 for c in chunks)
    assert all(TEXT[c.start : c.end] == c.text for c in chunks)
    assert all(c.text.rstrip()[-1] in ".!?" for c in chunks)


def test_sentence_overlap_repeats_last_sentence():
    chunks = chunk_sentences("One is here. Two is here. Three is here. Four is here.", 30, overlap=1)
    assert len(chunks) >= 3
    for a, b in zip(chunks, chunks[1:]):
        assert b.start < a.end  # overlapping


def test_sentence_long_sentence_is_hard_split():
    chunks = chunk_sentences("x" * 250, 100, overlap=0)
    assert [len(c.text) for c in chunks] == [100, 100, 50]


def test_recursive_prefers_paragraphs():
    text = "para one " * 5 + "\n\n" + "para two " * 5
    chunks = chunk_recursive(text, 60)
    assert len(chunks) == 2
    assert chunks[1].text.startswith("para two")
    assert "".join(c.text for c in chunks) == text


def test_recursive_covers_everything_and_limits_size():
    text = ("word " * 500).strip()
    chunks = chunk_recursive(text, 120)
    assert all(len(c.text) <= 120 for c in chunks)
    assert "".join(c.text for c in chunks) == text


def test_recursive_no_separators_hard_split():
    chunks = chunk_recursive("a" * 25, 10, separators=())
    assert [len(c.text) for c in chunks] == [10, 10, 5]


def test_chunk_text_dispatch():
    assert chunk_text(TEXT, "fixed", chunk_size=50, overlap=5)[0].text == TEXT[:50]
    with pytest.raises(ValueError):
        chunk_text(TEXT, "nope")
