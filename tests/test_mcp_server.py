"""MCP server tests: real MCP protocol (in-memory client), fake Gemini, so they run offline for $0."""
import json
from pathlib import Path

import anyio
import pytest

from mcp.client import Client

import pipelang.mcp_server as srv
from pipelang.llm.client import LLMResult

EX = Path(__file__).resolve().parents[1] / "examples"
TRIAGE = (EX / "01_triage.pipe").read_text()


class FakeLLM:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = 0

    def __call__(self, prompt, **kw):
        self.calls += 1
        text = self.responses.pop(0)
        if not isinstance(text, str):
            text = json.dumps(text)
        return LLMResult(text=text, prompt_tokens=10, output_tokens=5, cached=False, model="fake")


@pytest.fixture
def fake_llm(monkeypatch):
    def install(*responses):
        llm = FakeLLM(*responses)
        monkeypatch.setattr(srv, "LLM_OVERRIDE", llm)
        return llm
    return install


def call(name, **args):
    """Call a tool through the actual MCP protocol and return its structured result."""
    async def go():
        async with Client(srv.mcp) as client:
            res = await client.call_tool(name, args)
            assert not res.is_error, res.content
            return res.structured_content
    return anyio.run(go)


def call_error(name, **args):
    async def go():
        async with Client(srv.mcp) as client:
            res = await client.call_tool(name, args)
            assert res.is_error
            return res.content[0].text
    return anyio.run(go)


def test_tools_are_listed():
    async def go():
        async with Client(srv.mcp) as client:
            return {t.name for t in (await client.list_tools()).tools}
    names = anyio.run(go)
    assert names == {"pipelang_reference", "list_examples", "parse_program", "check_program",
                     "graph_program", "run_program", "generate_program"}


def test_check_valid_program_returns_signatures():
    out = call("check_program", source=TRIAGE)
    assert out["ok"] and out["status"] == "verified"
    assert out["pipelines"] == ["triage(doc: Text) -> Text"]
    assert "summarize(doc: Text) -> Summary" in out["steps"]


def test_check_by_file_path():
    out = call("check_program", file="examples/01_triage.pipe")
    assert out["ok"]


def test_check_semantic_error():
    out = call("check_program", file="examples/95_semantic_type_mismatch.pipe")
    assert not out["ok"] and out["phases"] == ["semantic"]
    assert any(d["error_code"] == "E112_ARG_TYPE_MISMATCH" for d in out["diagnostics"])


def test_check_syntax_error_has_hint():
    out = call("check_program", file="examples/91_syntax_nested_call.pipe")
    assert not out["ok"] and out["phases"] == ["syntax"]
    d = out["diagnostics"][0]
    assert d["error_code"] == "E010_NESTED_CALL" and d["hint"] and "rendered" in d


def test_parse_returns_ast():
    out = call("parse_program", source=TRIAGE)
    assert out["ast"]["kind"] == "program"


def test_graph_returns_dot():
    out = call("graph_program", source=TRIAGE)
    assert out["dot"].lstrip().startswith("digraph")


def test_needs_exactly_one_program_argument():
    assert "exactly one" in call_error("check_program")
    assert "exactly one" in call_error("check_program", source=TRIAGE, file="examples/01_triage.pipe")


def test_file_must_be_pipe():
    assert ".pipe" in call_error("check_program", file="README.md")


def test_run_executes_with_trace(fake_llm):
    llm = fake_llm({"text": "Broken on arrival", "sentiment": "negative"}, {"id": "T-1", "priority": 1})
    out = call("run_program", source=TRIAGE, inputs={"doc": "it broke"})
    assert out["ok"] and out["result"] == "Broken on arrival"
    assert [e["step"] for e in out["trace"]] == ["summarize", "escalate"]
    assert out["tokens"] == {"prompt": 20, "output": 10} and llm.calls == 2


def test_run_rejects_before_spending_tokens(fake_llm):
    llm = fake_llm()
    out = call("run_program", file="examples/95_semantic_type_mismatch.pipe", inputs={"doc": "x"})
    assert out["status"] == "rejected" and out["tokens"] == {"prompt": 0, "output": 0}
    assert llm.calls == 0


def test_generate_with_repair_loop(fake_llm):
    bad = TRIAGE.replace('s.sentiment == "negative"', 's.mood == "negative"')
    fake_llm(bad, TRIAGE)
    out = call("generate_program", request="triage support emails", retries=1)
    assert out["ok"] and len(out["attempts"]) == 2
    assert out["attempts"][0]["diagnostics"][0]["error_code"] == "E122_UNKNOWN_FIELD"
    assert out["pipelines"] == ["triage(doc: Text) -> Text"]


def test_generate_then_run(fake_llm):
    fake_llm(TRIAGE, {"text": "All good", "sentiment": "positive"})
    out = call("generate_program", request="triage", inputs={"doc": "love it"})
    assert out["run"]["ok"] and out["run"]["result"] == "All good"


def test_reference_and_examples():
    ref = call("pipelang_reference")
    assert "pipeline" in ref["guide"] and any(c["code"].startswith("E112") for c in ref["error_codes"])
    ex = call("list_examples")
    assert any(e["file"] == "examples/01_triage.pipe" for e in ex["examples"])


def test_google_errors_reach_the_agent(monkeypatch):
    class DefaultCredentialsError(Exception):
        pass

    def broken_llm(prompt, **kw):
        raise DefaultCredentialsError("Your default credentials were not found.")
    monkeypatch.setattr(srv, "LLM_OVERRIDE", broken_llm)
    msg = call_error("run_program", source=TRIAGE, inputs={"doc": "x"})
    assert "DefaultCredentialsError" in msg and "application-default login" in msg


def test_client_ignores_unexpanded_env(monkeypatch):
    from pipelang.llm import client
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "$GOOGLE_CLOUD_PROJECT")
    monkeypatch.setenv("GEMINI_MODEL", "")
    assert client._env("GOOGLE_CLOUD_PROJECT") is None and client._env("GEMINI_MODEL") is None
