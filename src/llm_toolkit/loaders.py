"""Document loaders for RAG: plain text, Markdown and PDF.

Every loader returns :class:`Document` objects that carry the text plus metadata
(source path, page number for PDFs, title for Markdown). PDF support needs the optional
``pypdf`` package (``pip install local-llm-toolkit[pdf]``); everything else is stdlib.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

TEXT_SUFFIXES = {".txt", ".text", ".rst", ".log"}
MARKDOWN_SUFFIXES = {".md", ".markdown"}
PDF_SUFFIXES = {".pdf"}
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | MARKDOWN_SUFFIXES | PDF_SUFFIXES

_FRONT_MATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*\n", re.DOTALL)
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", re.MULTILINE)
_BLANKS_RE = re.compile(r"\n{3,}")


class LoaderError(Exception):
    """Raised when a file cannot be loaded."""


@dataclass(frozen=True)
class Document:
    """Text extracted from a file together with where it came from."""

    text: str
    metadata: dict = field(default_factory=dict)

    @property
    def source(self) -> str:
        return str(self.metadata.get("source", ""))


def read_text(path: Path) -> str:
    """Read a text file, trying UTF-8 (with BOM) first, then Turkish Windows-1254, then Latin-1."""
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1254", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise LoaderError(f"cannot decode {path}")  # pragma: no cover - latin-1 never fails


def _normalise(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return _BLANKS_RE.sub("\n\n", text).strip()


def load_text(path: str | Path) -> list[Document]:
    path = Path(path)
    text = _normalise(read_text(path))
    return [Document(text, {"source": str(path), "type": "text"})] if text else []


def load_markdown(path: str | Path) -> list[Document]:
    """Load Markdown, dropping YAML front matter and using the first heading as the title."""
    path = Path(path)
    text = _FRONT_MATTER_RE.sub("", read_text(path), count=1)
    text = _normalise(text)
    if not text:
        return []
    meta = {"source": str(path), "type": "markdown"}
    heading = _HEADING_RE.search(text)
    if heading:
        meta["title"] = heading.group(1)
    return [Document(text, meta)]


def load_pdf(path: str | Path) -> list[Document]:
    """Load a PDF, one :class:`Document` per non-empty page (``page`` is 1-based)."""
    path = Path(path)
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise LoaderError("PDF support needs pypdf: pip install pypdf") from exc
    try:
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
    except Exception as exc:  # pypdf raises many error types for broken files
        raise LoaderError(f"cannot read PDF {path}: {exc}") from exc
    docs = []
    for number, page_text in enumerate(pages, start=1):
        text = _normalise(page_text)
        if text:
            docs.append(Document(text, {"source": str(path), "type": "pdf", "page": number}))
    return docs


def load_file(path: str | Path) -> list[Document]:
    """Load one file, choosing the loader from its suffix."""
    path = Path(path)
    if not path.is_file():
        raise LoaderError(f"not a file: {path}")
    suffix = path.suffix.lower()
    if suffix in PDF_SUFFIXES:
        return load_pdf(path)
    if suffix in MARKDOWN_SUFFIXES:
        return load_markdown(path)
    if suffix in TEXT_SUFFIXES:
        return load_text(path)
    raise LoaderError(f"unsupported file type: {path.suffix or path.name}")


def iter_files(root: str | Path, recursive: bool = True) -> Iterator[Path]:
    """Yield supported files under *root* in sorted order, skipping hidden directories."""
    root = Path(root)
    candidates = root.rglob("*") if recursive else root.glob("*")
    for path in sorted(candidates):
        rel_parts = path.relative_to(root).parts
        if any(part.startswith(".") for part in rel_parts):
            continue
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            yield path


def load_directory(
    root: str | Path, recursive: bool = True, skip_errors: bool = True
) -> list[Document]:
    """Load every supported file under *root*.

    With ``skip_errors`` (default) unreadable files are skipped; otherwise the first
    :class:`LoaderError` propagates.
    """
    root = Path(root)
    if root.is_file():
        return load_file(root)
    if not root.is_dir():
        raise LoaderError(f"not a file or directory: {root}")
    docs: list[Document] = []
    for path in iter_files(root, recursive):
        try:
            docs.extend(load_file(path))
        except LoaderError:
            if not skip_errors:
                raise
    return docs
