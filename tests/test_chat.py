import json

import pytest

from llm_toolkit import ChatMessage, OllamaError
from llm_toolkit.chat import ChatSession, build_parser, run_chat


class FakeClient:
    def __init__(self, replies=None, fail=False):
        self.replies = list(replies or ["pong"])
        self.fail = fail
        self.calls = []

    def stream_chat(self, model, messages, options=None):
        self.calls.append((model, list(messages)))
        if self.fail:
            raise OllamaError("boom")
        reply = self.replies.pop(0) if self.replies else "ok"
        yield from (reply[:2], reply[2:])

    def list_models(self):
        return ["llama3:8b", "mistral:7b"]


def drive(client, session, lines):
    it = iter(lines)
    out = []

    def read(_):
        try:
            return next(it)
        except StopIteration:
            raise EOFError

    run_chat(client, session, read=read, write=out.append, stream_write=out.append)
    return "\n".join(out)


def test_basic_exchange_and_system_prompt():
    c = FakeClient(["hello"])
    s = ChatSession("m", system="be brief")
    drive(c, s, ["hi"])
    assert [m.role for m in s.messages] == ["user", "assistant"]
    assert s.messages[1].content == "hello"
    assert c.calls[0][1][0] == ChatMessage("system", "be brief")


def test_commands_system_model_clear_undo():
    c = FakeClient(["a1", "a2"])
    s = ChatSession("m")
    drive(c, s, ["/system talk like a pirate", "q1", "q2", "/undo", "/model foo"])
    assert s.system == "talk like a pirate"
    assert [m.content for m in s.messages] == ["q1", "a1"]
    assert s.model == "foo"
    drive(c, s, ["/clear"])
    assert s.messages == []


def test_retry_regenerates_answer():
    c = FakeClient(["first", "second"])
    s = ChatSession("m")
    drive(c, s, ["question", "/retry"])
    assert [m.content for m in s.messages] == ["question", "second"]


def test_error_drops_question_and_continues():
    c = FakeClient(fail=True)
    s = ChatSession("m")
    out = drive(c, s, ["hi", "/help"])
    assert "[error] boom" in out and "Commands:" in out
    assert s.messages == []


def test_unknown_command_and_models():
    out = drive(FakeClient(), ChatSession("m"), ["/wat", "/models"])
    assert "Unknown command /wat" in out and "mistral:7b" in out


def test_save_load_roundtrip(tmp_path):
    f = tmp_path / "s.json"
    c = FakeClient(["yo"])
    s = ChatSession("m", system="sys")
    drive(c, s, ["hey", f"/save {f}"])
    data = json.loads(f.read_text())
    assert data["model"] == "m" and len(data["messages"]) == 2
    s2 = ChatSession("other")
    drive(c, s2, [f"/load {f}"])
    assert s2.model == "m" and s2.system == "sys" and s2.messages[0].content == "hey"


def test_load_errors(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(ValueError):
        ChatSession.load(bad)
    with pytest.raises(ValueError):
        ChatSession.from_dict({"messages": []})
    out = drive(FakeClient(), ChatSession("m"), [f"/load {bad}", "/load"])
    assert "[error]" in out and "Usage: /load" in out


def test_max_turns_trims_oldest():
    s = ChatSession("m", max_turns=1)
    for i in range(3):
        s.add_user(f"q{i}")
        s.add_assistant(f"a{i}")
    assert [m.content for m in s.messages] == ["q2", "a2"]


def test_undo_empty():
    assert ChatSession("m").undo() is False
    assert ChatSession("m").pop_last_question() is None


def test_parser_defaults():
    a = build_parser().parse_args([])
    assert a.model == "llama3" and a.max_turns is None
