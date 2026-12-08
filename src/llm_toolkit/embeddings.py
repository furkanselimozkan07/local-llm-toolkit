"""Embedding helper with a persistent on-disk cache.

Embedding a document collection is the slowest part of RAG indexing, and most
texts do not change between runs.  :class:`EmbeddingCache` stores vectors in a
small SQLite file keyed by ``sha256(model, text)``; :class:`CachedEmbedder`
only sends cache misses to Ollama (in batches) and keeps the output order.
"""

from __future__ import annotations

import hashlib
import sqlite3
from array import array
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Sequence, Union


class _Embedder(Protocol):
    def embed(self, model: str, texts: List[str]) -> List[List[float]]: ...


def cache_key(model: str, text: str) -> str:
    """Stable cache key: the same text under a different model never collides."""
    h = hashlib.sha256()
    h.update(model.encode("utf-8"))
    h.update(b"\0")
    h.update(text.encode("utf-8"))
    return h.hexdigest()


def _pack(vec: Sequence[float]) -> bytes:
    return array("f", vec).tobytes()


def _unpack(blob: bytes) -> List[float]:
    arr = array("f")
    arr.frombytes(blob)
    return arr.tolist()


class EmbeddingCache:
    """SQLite-backed ``(model, text) -> vector`` store (float32 precision).

    Use ``":memory:"`` as the path for a throw-away cache.
    """

    def __init__(self, path: Union[str, Path] = ":memory:") -> None:
        target = str(path)
        if target != ":memory:":
            p = Path(path).expanduser()
            p.parent.mkdir(parents=True, exist_ok=True)
            target = str(p)
        self._db = sqlite3.connect(target)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS embeddings ("
            "key TEXT PRIMARY KEY, model TEXT NOT NULL, vector BLOB NOT NULL)"
        )
        self._db.commit()

    def get(self, model: str, text: str) -> Optional[List[float]]:
        row = self._db.execute(
            "SELECT vector FROM embeddings WHERE key = ?", (cache_key(model, text),)
        ).fetchone()
        return _unpack(row[0]) if row else None

    def put(self, model: str, text: str, vector: Sequence[float]) -> None:
        self.put_many(model, [text], [vector])

    def put_many(self, model: str, texts: Sequence[str],
                 vectors: Sequence[Sequence[float]]) -> None:
        rows = [(cache_key(model, t), model, _pack(v)) for t, v in zip(texts, vectors)]
        self._db.executemany(
            "INSERT OR REPLACE INTO embeddings (key, model, vector) VALUES (?, ?, ?)", rows
        )
        self._db.commit()

    def __len__(self) -> int:
        return self._db.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]

    def clear(self, model: Optional[str] = None) -> int:
        """Delete everything (or one model's entries); returns rows removed."""
        if model is None:
            cur = self._db.execute("DELETE FROM embeddings")
        else:
            cur = self._db.execute("DELETE FROM embeddings WHERE model = ?", (model,))
        self._db.commit()
        return cur.rowcount

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> "EmbeddingCache":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class CachedEmbedder:
    """Wrap an Ollama client so repeated texts are embedded only once."""

    def __init__(self, client: _Embedder, model: str,
                 cache: Optional[EmbeddingCache] = None, batch_size: int = 32) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.client = client
        self.model = model
        self.cache = cache if cache is not None else EmbeddingCache()
        self.batch_size = batch_size
        self.hits = 0
        self.misses = 0

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        """Return one vector per input text, in order, using the cache."""
        result: List[Optional[List[float]]] = [None] * len(texts)
        pending: Dict[str, List[int]] = {}  # unique missing text -> indexes needing it
        for i, text in enumerate(texts):
            cached = self.cache.get(self.model, text)
            if cached is not None:
                result[i] = cached
                self.hits += 1
            else:
                pending.setdefault(text, []).append(i)
                self.misses += 1
        todo = list(pending)
        for start in range(0, len(todo), self.batch_size):
            batch = todo[start:start + self.batch_size]
            vectors = self.client.embed(self.model, batch)
            if len(vectors) != len(batch):
                raise RuntimeError(
                    f"expected {len(batch)} embeddings from {self.model}, got {len(vectors)}"
                )
            self.cache.put_many(self.model, batch, vectors)
            for text, vec in zip(batch, vectors):
                for idx in pending[text]:
                    result[idx] = list(vec)
        return result  # type: ignore[return-value]

    def embed_one(self, text: str) -> List[float]:
        return self.embed([text])[0]
