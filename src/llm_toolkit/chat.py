"""Interactive terminal chat with a local Ollama model.

The pure logic lives in :class:`ChatSession` (history, system prompt, JSON persistence) and
:func:`run_chat` (the read-eval loop with ``/commands``). Input/output are injectable so the
whole loop can be tested without a terminal or a running model.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Sequence

from .client import ChatMessage, OllamaClient, OllamaError

HELP_TEXT = """Commands:
  /help                 show this help
  /system <text>        set the system prompt (clears nothing else)
  /model <name>         switch model
  /models               list installed models
  /clear                forget the conversation (keeps system prompt)
  /undo                 remove the last question and answer
  /retry                regenerate the last answer
  /save <file.json>     save the session
  /load <file.json>     load a saved session
  /history              print the conversation
  /exit                 quit (also /quit, Ctrl-D)"""


@dataclass
class ChatSession:
    """Conversation state: model, optional system prompt and message history."""

    model: str
    system: Optional[str] = None
    messages: List[ChatMessage] = field(default_factory=list)
    max_turns: Optional[int] = None  # keep only the last N user/assistant exchanges

    def add_user(self, text: str) -> None:
        self.messages.append(ChatMessage("user", text))

    def add_assistant(self, text: str) -> None:
        self.messages.append(ChatMessage("assistant", text))
        self._trim()

    def _trim(self) -> None:
        if self.max_turns is not None and len(self.messages) > 2 * self.max_turns:
            self.messages = self.messages[-2 * self.max_turns:]

    def payload_messages(self) -> List[ChatMessage]:
        """Messages to send to the model, system prompt first."""
        head = [ChatMessage("system", self.system)] if self.system else []
        return head + list(self.messages)

    def clear(self) -> None:
        self.messages.clear()

    def undo(self) -> bool:
        """Drop the last user message and any answer after it. Returns False if empty."""
        for i in range(len(self.messages) - 1, -1, -1):
            if self.messages[i].role == "user":
                del self.messages[i:]
                return True
        return False

    def pop_last_question(self) -> Optional[str]:
        """Remove the last exchange and return the user text (for ``/retry``)."""
        for i in range(len(self.messages) - 1, -1, -1):
            if self.messages[i].role == "user":
                text = self.messages[i].content
                del self.messages[i:]
                return text
        return None

    def to_dict(self) -> dict:
        return {"version": 1, "model": self.model, "system": self.system,
                "messages": [m.to_dict() for m in self.messages]}

    @classmethod
    def from_dict(cls, data: dict) -> "ChatSession":
        try:
            msgs = [ChatMessage(m["role"], m["content"]) for m in data.get("messages", [])]
            return cls(model=data["model"], system=data.get("system"), messages=msgs)
        except (KeyError, TypeError) as exc:
            raise ValueError(f"invalid session data: {exc!r}") from exc

    def save(self, path: "str | Path") -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
                              encoding="utf-8")

    @classmethod
    def load(cls, path: "str | Path") -> "ChatSession":
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} is not valid JSON: {exc}") from exc
        return cls.from_dict(data)

    def format_history(self) -> str:
        if not self.messages:
            return "(empty)"
        return "\n".join(f"[{m.role}] {m.content}" for m in self.messages)


def run_chat(client: OllamaClient, session: ChatSession,
             read: Callable[[str], str] = input,
             write: Callable[[str], None] = print,
             stream_write: Optional[Callable[[str], None]] = None) -> ChatSession:
    """Run the chat loop until ``/exit`` or EOF and return the final session."""
    emit = stream_write or (lambda s: write(s))

    def answer() -> None:
        pieces: List[str] = []
        try:
            for piece in client.stream_chat(session.model, session.payload_messages()):
                pieces.append(piece)
                emit(piece)
        except OllamaError as exc:
            write(f"\n[error] {exc}")
            session.messages.pop()  # drop the unanswered question
            return
        write("")
        session.add_assistant("".join(pieces))

    write(f"Chatting with {session.model}. Type /help for commands.")
    while True:
        try:
            line = read("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            write("")
            break
        if not line:
            continue
        if not line.startswith("/"):
            session.add_user(line)
            answer()
            continue
        cmd, _, arg = line.partition(" ")
        arg = arg.strip()
        cmd = cmd.lower()
        if cmd in ("/exit", "/quit"):
            break
        elif cmd == "/help":
            write(HELP_TEXT)
        elif cmd == "/system":
            session.system = arg or None
            write("System prompt " + ("set." if arg else "cleared."))
        elif cmd == "/model":
            if arg:
                session.model = arg
                write(f"Model: {arg}")
            else:
                write(f"Current model: {session.model}")
        elif cmd == "/models":
            try:
                write("\n".join(client.list_models()) or "(no models installed)")
            except OllamaError as exc:
                write(f"[error] {exc}")
        elif cmd == "/clear":
            session.clear()
            write("Conversation cleared.")
        elif cmd == "/undo":
            write("Removed last exchange." if session.undo() else "Nothing to undo.")
        elif cmd == "/retry":
            question = session.pop_last_question()
            if question is None:
                write("Nothing to retry.")
            else:
                session.add_user(question)
                answer()
        elif cmd in ("/save", "/load"):
            if not arg:
                write(f"Usage: {cmd} <file.json>")
                continue
            try:
                if cmd == "/save":
                    session.save(arg)
                    write(f"Saved to {arg}")
                else:
                    loaded = ChatSession.load(arg)
                    session.model, session.system = loaded.model, loaded.system
                    session.messages = loaded.messages
                    write(f"Loaded {len(loaded.messages)} messages (model {loaded.model}).")
            except (OSError, ValueError) as exc:
                write(f"[error] {exc}")
        elif cmd == "/history":
            write(session.format_history())
        else:
            write(f"Unknown command {cmd}. Try /help.")
    return session


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llm-chat", description="Chat with a local Ollama model.")
    p.add_argument("-m", "--model", default="llama3", help="model name (default: llama3)")
    p.add_argument("-s", "--system", help="system prompt")
    p.add_argument("--host", default="http://localhost:11434", help="Ollama server URL")
    p.add_argument("--load", metavar="FILE", help="resume a saved session JSON")
    p.add_argument("--save", metavar="FILE", help="write the session to FILE on exit")
    p.add_argument("--max-turns", type=int, help="keep only the last N exchanges in context")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.load:
        try:
            session = ChatSession.load(args.load)
        except (OSError, ValueError) as exc:
            print(f"error: {exc}")
            return 2
        if args.system:
            session.system = args.system
    else:
        session = ChatSession(model=args.model, system=args.system)
    session.max_turns = args.max_turns
    client = OllamaClient(args.host)
    run_chat(client, session, stream_write=lambda s: print(s, end="", flush=True))
    if args.save:
        session.save(args.save)
        print(f"Session saved to {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
