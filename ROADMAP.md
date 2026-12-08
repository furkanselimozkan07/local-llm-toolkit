# Roadmap

## Vision
A small, dependency-light Python toolkit for working with LLMs that run locally through
[Ollama](https://ollama.com): talk to models, ask questions about your own documents (RAG),
test prompts, and compare local models on speed and quality — all offline and testable
without a running model.

## Backlog
- [x] Project layout + typed Ollama HTTP client (generate, chat, streaming, embeddings)
- [x] Interactive CLI chat (`llm-chat`) with history, system prompt and `/commands`
- [x] Persist and resume chat sessions as JSON
- [x] Text chunking utilities (fixed size, overlap, sentence-aware)
- [x] Document loaders: `.txt`, `.md`, `.pdf`
- [x] Embedding helper with on-disk cache
- [ ] Cosine-similarity vector store (pure Python/NumPy) with save/load
- [ ] RAG pipeline: index a folder, retrieve top-k, build the prompt
- [ ] `llm-rag` CLI: `index` and `ask` commands with source citations
- [ ] Prompt template engine with variables and few-shot examples
- [ ] Prompt test-suite format (YAML/JSON) with assertions (contains, regex, JSON schema)
- [ ] Prompt test runner CLI with pass/fail report
- [ ] Model benchmark: tokens/s, time to first token, memory notes
- [ ] Model comparison report (Markdown table) across several models
- [ ] LLM-as-judge quality scoring for comparisons
- [ ] Tool/function-calling agent loop with a few built-in tools (calculator, file reader)
- [ ] Structured JSON output helper with validation and retry
- [ ] Conversation memory: sliding window and summarisation
- [ ] Example notebooks / scripts in `examples/`
- [ ] GitHub Actions CI running pytest

## Changelog
- 2026-12-08 — Added `embeddings.py`: SQLite-backed `EmbeddingCache` (float32, keyed by model+text hash) and `CachedEmbedder` that batches only cache misses, dedupes inputs and preserves order; 8 tests.
- 2026-11-29 — Added `loaders.py`: `.txt`/`.md`/`.pdf` loaders (pypdf optional) with per-page PDF metadata, Markdown front-matter stripping + title, Turkish cp1254 fallback and recursive directory loading; 12 tests.
- 2026-11-16 — Added `chunking.py`: fixed-window, sentence-aware and recursive (paragraph → line → sentence → word) chunkers
  returning `Chunk` objects with source offsets; 10 tests.
- 2026-11-02 — Added `llm-chat` CLI (`chat.py`): streaming chat loop with system prompt, `/commands`
  (model, undo, retry, history, save/load), JSON session persistence and `--max-turns` window; 10 tests.
- 2026-10-26 — Set up package layout (`src/llm_toolkit`, tests, pyproject, MIT license) and added
  `OllamaClient` with generate/chat/streaming/embeddings and tokens-per-second stats; 8 tests
  against an in-process fake Ollama server.
