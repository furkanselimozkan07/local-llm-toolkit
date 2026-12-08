import pytest

from llm_toolkit.embeddings import CachedEmbedder, EmbeddingCache, cache_key


class FakeClient:
    def __init__(self):
        self.calls = []

    def embed(self, model, texts):
        self.calls.append((model, list(texts)))
        return [[float(len(t)), 0.5] for t in texts]


def test_cache_key_depends_on_model_and_text():
    assert cache_key("a", "x") == cache_key("a", "x")
    assert cache_key("a", "x") != cache_key("b", "x")
    assert cache_key("a", "bx") != cache_key("ab", "x")


def test_cache_roundtrip_and_clear():
    c = EmbeddingCache()
    assert c.get("m", "hi") is None
    c.put("m", "hi", [1.0, 2.5])
    assert c.get("m", "hi") == [1.0, 2.5]
    assert c.get("other", "hi") is None
    c.put("o", "hi", [0.0])
    assert len(c) == 2
    assert c.clear("o") == 1
    assert c.clear() == 1


def test_cache_persists_on_disk(tmp_path):
    p = tmp_path / "sub" / "cache.db"
    with EmbeddingCache(p) as c:
        c.put("m", "t", [0.25])
    with EmbeddingCache(p) as c:
        assert c.get("m", "t") == [0.25]


def test_embedder_only_requests_misses_and_keeps_order():
    client = FakeClient()
    e = CachedEmbedder(client, "m")
    first = e.embed(["aa", "b"])
    second = e.embed(["b", "ccc", "aa"])
    assert first == [[2.0, 0.5], [1.0, 0.5]]
    assert second == [[1.0, 0.5], [3.0, 0.5], [2.0, 0.5]]
    assert client.calls == [("m", ["aa", "b"]), ("m", ["ccc"])]
    assert (e.hits, e.misses) == (2, 3)


def test_duplicates_in_one_call_embedded_once_and_batched():
    client = FakeClient()
    e = CachedEmbedder(client, "m", batch_size=2)
    out = e.embed(["a", "a", "bb", "ccc"])
    assert [v[0] for v in out] == [1.0, 1.0, 2.0, 3.0]
    assert client.calls == [("m", ["a", "bb"]), ("m", ["ccc"])]


def test_wrong_vector_count_raises():
    class Bad:
        def embed(self, model, texts):
            return []

    with pytest.raises(RuntimeError):
        CachedEmbedder(Bad(), "m").embed(["x"])


def test_invalid_batch_size():
    with pytest.raises(ValueError):
        CachedEmbedder(FakeClient(), "m", batch_size=0)


def test_empty_input():
    client = FakeClient()
    assert CachedEmbedder(client, "m").embed([]) == []
    assert client.calls == []
