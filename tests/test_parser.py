from pathlib import Path

import pytest

from pipelang import ast_nodes as A
from pipelang.diagnostics import PipeLangError
from pipelang.parser import parse

EX = Path(__file__).resolve().parents[1] / "examples"
VALID = ["01_triage.pipe", "02_extract_classify.pipe", "03_summarize_critique.pipe",
         "95_semantic_type_mismatch.pipe"]
INVALID = {
    "90_syntax_missing_brace.pipe": "E003_UNEXPECTED_EOF",
    "91_syntax_nested_call.pipe": "E010_NESTED_CALL",
    "92_syntax_bad_char.pipe": "E002_INVALID_CHARACTER",
}


@pytest.mark.parametrize("name", VALID)
def test_valid_examples_parse(name):
    prog = parse((EX / name).read_text())
    assert isinstance(prog, A.Program) and prog.decls


@pytest.mark.parametrize("name,code", INVALID.items())
def test_invalid_examples_give_diagnostic(name, code):
    with pytest.raises(PipeLangError) as ei:
        parse((EX / name).read_text())
    d = ei.value.diagnostics[0]
    assert d.phase == "syntax" and d.error_code == code and d.line


@pytest.mark.parametrize("name", VALID)
def test_json_round_trip(name):
    """The Canonical AST must survive JSON -> model, because Condition (b)
    hydrates it straight from Gemini's JSON output."""
    prog = parse((EX / name).read_text())
    again = A.Program.model_validate_json(prog.model_dump_json())
    assert again.model_dump() == prog.model_dump()


def test_triage_structure():
    prog = parse((EX / "01_triage.pipe").read_text())
    pipe = [d for d in prog.decls if isinstance(d, A.PipelineDecl)][0]
    let, if_, ret = pipe.body
    assert isinstance(let, A.Let) and let.retry == 2 and let.value.step == "summarize"
    assert isinstance(if_.condition, A.Compare) and if_.condition.op == "=="
    assert if_.condition.left.model_dump() == A.FieldAccess(base="s", path=["sentiment"]).model_dump()
    assert isinstance(ret, A.Return)


def test_precedence_and_binds_tighter_than_or():
    src = 'step f(x: Text) -> Text\npipeline p(a: Int) { if a < 1 or a > 2 and a != 5 { f(a) } }'
    cond = parse(src).decls[1].body[0].condition
    assert isinstance(cond, A.Or)
    assert isinstance(cond.operands[1], A.And)


def test_json_schema_generates():
    schema = A.Program.model_json_schema()
    assert "$defs" in schema
