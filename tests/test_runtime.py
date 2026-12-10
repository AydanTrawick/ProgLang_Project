"""Runtime + generation tests with a fake Gemini, so they run offline and cost nothing."""
import json
from pathlib import Path

import pytest

from pipelang.diagnostics import PipeLangError
from pipelang.llm.client import LLMResult
from pipelang.parser import parse
from pipelang.runtime import execute, generate_program, type_schema

EX = Path(__file__).resolve().parents[1] / "examples"


class FakeLLM:
    """Returns queued responses in order and records every call."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, prompt, **kw):
        self.calls.append({"prompt": prompt, **kw})
        text = self.responses.pop(0)
        if not isinstance(text, str):
            text = json.dumps(text)
        return LLMResult(text=text, prompt_tokens=10, output_tokens=5, cached=False, model="fake")


def triage():
    return parse((EX / "01_triage.pipe").read_text())


def test_schema_from_types():
    prog = triage()
    types = {d.name: d for d in prog.decls if d.kind == "type_decl"}
    step = [d for d in prog.decls if d.kind == "step_decl"][0]
    assert type_schema(step.returns, types) == {
        "type": "object",
        "properties": {"text": {"type": "string"},
                       "sentiment": {"type": "string", "enum": ["positive", "neutral", "negative"]}},
        "required": ["text", "sentiment"],
    }


def test_negative_branch_escalates():
    llm = FakeLLM({"text": "Broken on arrival", "sentiment": "negative"}, {"id": "T-1", "priority": 1})
    result, trace = execute(triage(), {"doc": "it broke"}, llm=llm)
    assert result == "Broken on arrival"
    assert [e["step"] for e in trace.events] == ["summarize", "escalate"]
    assert llm.calls[0]["response_schema"]["required"] == ["text", "sentiment"]
    assert trace.prompt_tokens == 20


def test_positive_branch_skips_escalation():
    llm = FakeLLM({"text": "Love it", "sentiment": "positive"})
    result, trace = execute(triage(), {"doc": "great"}, llm=llm)
    assert result == "Love it" and len(llm.calls) == 1


def test_retry_on_bad_step_output():
    llm = FakeLLM({"text": "x", "sentiment": "furious"}, {"text": "x", "sentiment": "neutral"})
    result, trace = execute(triage(), {"doc": "meh"}, llm=llm)
    assert trace.events[0]["attempts"] == 2


def test_retry_budget_exhausted():
    bad = {"text": "x", "sentiment": "furious"}
    with pytest.raises(PipeLangError) as ei:
        execute(triage(), {"doc": "meh"}, llm=FakeLLM(bad, bad, bad))   # retry 2 -> 3 attempts
    assert ei.value.diagnostics[0].error_code == "E200_STEP_OUTPUT_INVALID"


def test_unverified_program_never_runs():
    llm = FakeLLM()
    with pytest.raises(PipeLangError):
        execute(parse((EX / "95_semantic_type_mismatch.pipe").read_text()), {"doc": "x"}, llm=llm)
    assert llm.calls == []          # rejected before any tokens were spent


GOOD = (EX / "01_triage.pipe").read_text()
BAD = GOOD.replace('== "negative"', '== "angry"')


def test_generate_condition_a_ok():
    res = generate_program("triage support emails", "a", llm=FakeLLM("```pipelang\n" + GOOD + "```"))
    assert res.ok and len(res.attempts) == 1


def test_generate_rejects_without_repair():
    res = generate_program("triage", "a", max_retries=0, llm=FakeLLM(BAD))
    assert not res.ok and res.attempts[0].diagnostics[0].error_code == "E141_NOT_AN_ENUM_VALUE"


def test_repair_loop_feeds_diagnostics_back():
    llm = FakeLLM(BAD, GOOD)
    res = generate_program("triage", "a", max_retries=3, llm=llm)
    assert res.ok and len(res.attempts) == 2
    assert "E141_NOT_AN_ENUM_VALUE" in llm.calls[1]["prompt"]


def test_generate_condition_b_json_ast():
    ast_json = parse(GOOD).model_dump_json()
    llm = FakeLLM(ast_json)
    res = generate_program("triage", "b", llm=llm)
    assert res.ok and "decls" in llm.calls[0]["response_schema"]["properties"]


def test_condition_b_schema_error_is_a_diagnostic():
    res = generate_program("triage", "b", llm=FakeLLM('{"kind": "program", "decls": [{"kind": "nope"}]}'))
    assert not res.ok and res.attempts[0].diagnostics[0].error_code == "E020_SCHEMA_INVALID"
