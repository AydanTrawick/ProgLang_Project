"""Lexer/parser: DSL text -> Lark parse tree -> Canonical AST (Pydantic).

Pipeline:  source text --(Lark LALR)--> parse tree --(ToAST)--> Program
"""
from __future__ import annotations

from pathlib import Path

from lark import Lark, Token, Transformer, v_args
from lark.exceptions import UnexpectedCharacters, UnexpectedEOF, UnexpectedToken

from . import ast_nodes as A
from .diagnostics import Diagnostic, PipeLangError

_GRAMMAR = (Path(__file__).parent / "grammar.lark").read_text()

# propagate_positions=True gives every tree node a .meta.line / .meta.column.
_lark = Lark(_GRAMMAR, parser="lalr", propagate_positions=True, maybe_placeholders=True)

# Friendlier names for terminals in error messages.
_PRETTY = {
    "NAME": "a name", "STRING": "a string", "INT": "a number", "COMP_OP": "a comparison (==, !=, <, ...)",
    "LBRACE": "'{'", "RBRACE": "'}'", "LPAR": "'('", "RPAR": "')'", "LSQB": "'['", "RSQB": "']'",
    "COMMA": "','", "COLON": "':'", "EQUAL": "'='", "DOT": "'.'", "__ANON_0": "'->'",
}


def _span(meta) -> A.Span | None:
    return A.Span(line=meta.line, column=meta.column) if getattr(meta, "line", None) else None


@v_args(meta=True)
class ToAST(Transformer):
    """Turns each grammar rule into the matching Pydantic node."""

    # ---- program / declarations
    def start(self, meta, decls):
        return A.Program(decls=decls, span=_span(meta))

    def type_decl(self, meta, ch):
        name, *fields = ch
        return A.TypeDecl(name=str(name), fields=fields, span=_span(meta))

    def field(self, meta, ch):
        return A.FieldDecl(name=str(ch[0]), type=ch[1], span=_span(meta))

    def step_decl(self, meta, ch):
        name, params, ret = ch
        return A.StepDecl(name=str(name), params=params or [], returns=ret, span=_span(meta))

    def pipeline_decl(self, meta, ch):
        name, params, ret, body = ch
        return A.PipelineDecl(name=str(name), params=params or [], returns=ret, body=body, span=_span(meta))

    def params(self, meta, ch):
        return ch

    def param(self, meta, ch):
        return A.Param(name=str(ch[0]), type=ch[1], span=_span(meta))

    # ---- types
    def named_type(self, meta, ch):
        return A.NamedType(name=str(ch[0]), span=_span(meta))

    def enum_type(self, meta, ch):
        return A.EnumType(values=[s[1:-1] for s in ch], span=_span(meta))

    def list_type(self, meta, ch):
        return A.ListType(item=ch[0], span=_span(meta))

    # ---- statements
    def block(self, meta, stmts):
        return stmts

    def let_stmt(self, meta, ch):
        name, call, retry = ch
        return A.Let(name=str(name), value=call, retry=retry, span=_span(meta))

    def let_value(self, meta, ch):
        return A.Let(name=str(ch[0]), value=ch[1], span=_span(meta))

    def call_stmt(self, meta, ch):
        return A.CallStmt(call=ch[0], retry=ch[1], span=_span(meta))

    def if_stmt(self, meta, ch):
        cond, then_b, else_b = ch
        return A.If(condition=cond, then_body=then_b, else_body=else_b or [], span=_span(meta))

    def return_stmt(self, meta, ch):
        return A.Return(value=ch[0], span=_span(meta))

    def retry(self, meta, ch):
        return int(ch[0])

    def call(self, meta, ch):
        name, args = ch
        return A.Call(step=str(name), args=args or [], span=_span(meta))

    def args(self, meta, ch):
        return ch

    # ---- conditions
    def comparison(self, meta, ch):
        left, op, right = ch
        return A.Compare(op=str(op), left=left, right=right, span=_span(meta))

    def truthy(self, meta, ch):
        return A.Truthy(value=ch[0], span=_span(meta))

    # A single operand means no `or`/`and` was written: don't wrap it.
    def or_expr(self, meta, ch):
        return ch[0] if len(ch) == 1 else A.Or(operands=ch, span=_span(meta))

    def and_expr(self, meta, ch):
        return ch[0] if len(ch) == 1 else A.And(operands=ch, span=_span(meta))

    def not_expr(self, meta, ch):
        return A.Not(operand=ch[0], span=_span(meta))

    # ---- atoms
    def var(self, meta, ch):
        return A.Var(name=str(ch[0]), span=_span(meta))

    def field_access(self, meta, ch):
        return A.FieldAccess(base=str(ch[0]), path=[str(t) for t in ch[1:]], span=_span(meta))

    def string_lit(self, meta, ch):
        return A.StringLit(value=str(ch[0])[1:-1], span=_span(meta))

    def int_lit(self, meta, ch):
        return A.IntLit(value=int(ch[0]), span=_span(meta))

    def true_lit(self, meta, ch):
        return A.BoolLit(value=True, span=_span(meta))

    def false_lit(self, meta, ch):
        return A.BoolLit(value=False, span=_span(meta))


# Common mistakes, taught to Lark by example. When a parse fails, Lark
# checks which of these broken snippets fails in the same parser state,
# and we report the matching code, message and hint.
_STEP = "step a(x: Text) -> Text\n"
_KNOWN_ERRORS = {
    ("E010_NESTED_CALL", "Step calls can't be nested inside other calls.",
     "Bind the inner call first: `let tmp = inner(x)` then `outer(tmp)`."): [
        _STEP + "pipeline p(x: Text) { let y = a(a(x)) }",
        _STEP + "pipeline p(x: Text) { a(a(x)) }",
    ],
    ("E011_MISSING_ARROW", "Step declarations need a return type.",
     "Write `step name(param: Type) -> ReturnType`."): [
        "step a(x: Text)",
        "step a(x: Text) Text",
        "step a(x: Text) step",
    ],
    ("E012_MISSING_TYPE", "Every parameter and field needs a type annotation.",
     "Write `name: Type`, e.g. `doc: Text`."): [
        "step a(x) -> Text",
        "step a(x, y: Text) -> Text",
        "type T { a }",
        "type T { a, b: Text }",
    ],
    ("E013_RETRY_NEEDS_INT", "`retry` must be followed by a whole number.",
     "Example: `let s = summarize(doc) retry 2`."): [
        _STEP + "pipeline p(x: Text) { let y = a(x) retry }",
        _STEP + "pipeline p(x: Text) { let y = a(x) retry two }",
    ],
    ("E014_IF_NEEDS_BRACES", "`if` and `else` bodies must be wrapped in { }.",
     "Write `if cond { ... } else { ... }`."): [
        _STEP + "pipeline p(x: Text) { if x then a(x) }",
        _STEP + "pipeline p(x: Text) { if x == \"a\" a(x) }",
        _STEP + "pipeline p(x: Text) { if x { a(x) } else a(x) }",
    ],
    ("E015_SINGLE_EQUALS", "Use `==` to compare values; `=` is only for `let`.",
     "Example: `if s.sentiment == \"negative\" { ... }`."): [
        _STEP + "pipeline p(x: Text) { if x = \"a\" { } }",
    ],
}


def _match_known(e, source: str):
    try:
        label = e.match_examples(_lark.parse, _KNOWN_ERRORS, use_accepts=True)
    except Exception:
        return None
    return label


def _syntax_diagnostic(e: Exception, source: str) -> Diagnostic:
    if isinstance(e, (UnexpectedToken, UnexpectedCharacters)):
        known = _match_known(e, source)
        if known:
            code, msg, hint = known
            return Diagnostic(phase="syntax", error_code=code, message=msg, hint=hint,
                              line=e.line, column=e.column)
    if isinstance(e, UnexpectedEOF):
        lines = source.splitlines() or [""]
        return Diagnostic(
            phase="syntax", error_code="E003_UNEXPECTED_EOF",
            message="Program ended unexpectedly.",
            hint="Check for a missing '}' or ')'.",
            line=len(lines), column=len(lines[-1]) + 1,
        )
    if isinstance(e, UnexpectedToken):
        if e.token.type == "$END":
            lines = source.splitlines() or [""]
            return Diagnostic(
                phase="syntax", error_code="E003_UNEXPECTED_EOF",
                message="Program ended unexpectedly.",
                hint="Check for a missing '}' or ')'.",
                line=len(lines), column=len(lines[-1]) + 1,
            )
        expected = sorted({_PRETTY.get(t, repr(t.lower())) for t in e.expected})
        return Diagnostic(
            phase="syntax", error_code="E001_UNEXPECTED_TOKEN",
            message=f"Unexpected {e.token!r}.",
            hint="Expected one of: " + ", ".join(expected[:8]),
            line=e.line, column=e.column,
        )
    if isinstance(e, UnexpectedCharacters):
        return Diagnostic(
            phase="syntax", error_code="E002_INVALID_CHARACTER",
            message=f"Invalid character {source[e.pos_in_stream]!r}.",
            hint="Strings use double quotes; comments start with '#'.",
            line=e.line, column=e.column,
        )
    return Diagnostic(phase="syntax", error_code="E000_SYNTAX", message=str(e))


def parse_tree(source: str):
    """Raw Lark parse tree (useful for the live demo: tree.pretty())."""
    try:
        return _lark.parse(source)
    except (UnexpectedToken, UnexpectedCharacters, UnexpectedEOF) as e:
        raise PipeLangError([_syntax_diagnostic(e, source)]) from None


def parse(source: str) -> A.Program:
    """DSL text -> Canonical AST. Raises PipeLangError with a syntax Diagnostic."""
    return ToAST().transform(parse_tree(source))
