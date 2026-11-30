from pathlib import Path

import pytest

from pipelang.checker import check
from pipelang.parser import parse

EX = Path(__file__).resolve().parents[1] / "examples"


def codes(src: str) -> list[str]:
    return [d.error_code for d in check(parse(src))]


@pytest.mark.parametrize("name", ["01_triage.pipe", "02_extract_classify.pipe", "03_summarize_critique.pipe"])
def test_valid_examples_verify(name):
    assert check(parse((EX / name).read_text())) == []


@pytest.mark.parametrize("name,expected", [
    ("95_semantic_type_mismatch.pipe", ["E112_ARG_TYPE_MISMATCH"]),
    ("96_semantic_unknown_field.pipe", ["E122_UNKNOWN_FIELD"]),
    ("97_semantic_bad_enum.pipe", ["E141_NOT_AN_ENUM_VALUE"]),
    ("98_semantic_retry_budget.pipe", ["E130_RETRY_LIMIT", "E150_RETURN_TYPE_MISMATCH"]),
])
def test_semantic_examples_rejected(name, expected):
    diags = check(parse((EX / name).read_text()))
    assert [d.error_code for d in diags] == expected
    assert all(d.phase == "semantic" and d.line and d.hint for d in diags)


S = 'type Summary { text: Text, sentiment: Enum["pos", "neg"] }\nstep summarize(doc: Text) -> Summary\n'


def test_unknown_step():
    assert codes(S + "pipeline p(d: Text) { let s = summarise(d) }") == ["E110_UNKNOWN_STEP"]


def test_arity():
    assert codes(S + "pipeline p(d: Text) { let s = summarize(d, d) }") == ["E111_ARITY"]


def test_undefined_variable():
    assert codes(S + "pipeline p(d: Text) { let s = summarize(x) }") == ["E120_UNDEFINED_VARIABLE"]


def test_let_in_branch_does_not_leak():
    src = S + 'pipeline p(d: Text) { if true { let s = summarize(d) } return s }'
    assert codes(src) == ["E120_UNDEFINED_VARIABLE"]


def test_redefined_variable():
    assert codes(S + "pipeline p(d: Text) { let s = summarize(d)\n let s = summarize(d) }") == ["E123_REDEFINED_VARIABLE"]


def test_unknown_type():
    assert codes("step f(x: Txt) -> Text") == ["E101_UNKNOWN_TYPE"]


def test_duplicate_declaration():
    assert codes("step f(x: Text) -> Text\nstep f(x: Text) -> Int") == ["E100_DUPLICATE_DECLARATION"]


def test_ordering_needs_int():
    assert codes(S + 'pipeline p(d: Text) { let s = summarize(d) if s.text > 3 { } }') == ["E142_ORDERING_NOT_INT"]


def test_condition_must_be_bool():
    assert codes(S + 'pipeline p(d: Text) { let s = summarize(d) if s.text { } }') == ["E143_CONDITION_NOT_BOOL"]


def test_incomparable():
    assert codes(S + 'pipeline p(d: Text) { let s = summarize(d) if s.text == 3 { } }') == ["E140_INCOMPARABLE"]


def test_field_on_non_record():
    assert codes(S + 'pipeline p(d: Text) { if d.x == "a" { } }') == ["E121_NOT_A_RECORD"]


def test_enum_flows_into_text_but_not_back():
    ok = S + "step tag(label: Text) -> Text\npipeline p(d: Text) { let s = summarize(d)\n let t = tag(s.sentiment) }"
    assert codes(ok) == []
    bad = S + 'step route(s: Enum["pos", "neg"]) -> Text\npipeline p(d: Text) { route(d) }'
    assert codes(bad) == ["E112_ARG_TYPE_MISMATCH"]


def test_string_literal_into_enum_param():
    src = S + 'step route(s: Enum["pos", "neg"]) -> Text\npipeline p(d: Text) { route("pos")\n route("meh") }'
    assert codes(src) == ["E112_ARG_TYPE_MISMATCH"]


def test_checker_works_on_json_ast():
    """Condition (b): an AST hydrated from JSON (no spans) is checked identically."""
    from pipelang import ast_nodes as A
    prog = A.Program.model_validate_json(parse((EX / "95_semantic_type_mismatch.pipe").read_text()).model_dump_json())
    diags = check(prog)
    assert [d.error_code for d in diags] == ["E112_ARG_TYPE_MISMATCH"] and diags[0].line is None
