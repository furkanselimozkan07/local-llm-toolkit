# local-llm-toolkit

Python tools for running LLMs locally with [Ollama](https://ollama.com): chat from the command
line, ask questions about your own documents (RAG), test prompts and compare local models.
See [ROADMAP.md](ROADMAP.md) for what is done and what is planned.

*(Türkçe: Kendi belgelerinle soru-cevap yapan bir araç (RAG), komut satırı sohbet, prompt testi ve yerel modelleri karşılaştırma.)*

## Features
- Typed `OllamaClient`: list models, `generate`, `chat`, streaming variants, embeddings
- Tokens-per-second statistics for every non-streamed generation
- Clear `OllamaError` for unreachable servers and API errors
- `llm-chat`: interactive streaming chat with `/system`, `/model`, `/undo`, `/retry`, `/save`, `/load`
- Chat sessions persist as JSON and can be resumed (`llm-chat --load s.json --save s.json`)
- Text chunking for RAG (`fixed`, `sentence`, `recursive`) with character offsets back to the source
- Document loaders for RAG: `.txt`, `.md` (front matter stripped, title detected) and `.pdf` (per page, needs `pypdf`)
- Embedding helper with a persistent SQLite cache (`CachedEmbedder`): re-indexing only embeds new or changed text
- Fully tested without a model, using an in-process fake Ollama server

## Install
```bash
git clone https://github.com/furkanselimozkan07/local-llm-toolkit
cd local-llm-toolkit
pip install -e ".[dev]"
```

## Usage
```python
from llm_toolkit import ChatMessage, OllamaClient

client = OllamaClient()                      # http://localhost:11434
print(client.list_models())

res = client.generate("llama3", "Explain PID control in one sentence.")
print(res.text, f"({res.tokens_per_second:.1f} tok/s)")

for piece in client.stream_chat("llama3", [ChatMessage("user", "Hello!")]):
    print(piece, end="", flush=True)

vectors = client.embed("nomic-embed-text", ["first text", "second text"])
```

### Chunking
```python
from llm_toolkit.chunking import chunk_text

for c in chunk_text(open("notes.md").read(), "recursive", chunk_size=800):
    print(c.index, c.start, c.text[:40])
```
Strategies: `fixed` (window + character overlap), `sentence` (whole sentences, overlap in
sentences) and `recursive` (paragraphs → lines → sentences → words). Design inspired by the
splitters in [LangChain](https://github.com/langchain-ai/langchain); implementation is original.

### Document loaders
```python
from llm_toolkit.loaders import load_directory, load_file

docs = load_directory("notes/")          # .txt / .md / .pdf, recursive, hidden dirs skipped
for d in load_file("lecture.pdf"):       # one Document per PDF page
    print(d.metadata["source"], d.metadata["page"], d.text[:60])
```
PDF support: `pip install -e ".[pdf]"`. Text files fall back from UTF-8 to Windows-1254 (Turkish).

### Chat CLI
```bash
llm-chat -m llama3 -s "You are a concise tutor" --save session.json
llm-chat --load session.json --max-turns 10
```
Type `/help` inside the chat for all commands.

## Tests
```bash
pytest
```

## License
MIT
