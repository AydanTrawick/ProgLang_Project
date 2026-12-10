"""End-to-end vertical slice: English request -> verified PipeLang -> Gemini execution.

    request --Gemini--> program --parse/hydrate--> AST --checker--> verified AST
            --executor--> each step runs on Gemini with response_schema = its return type

Gemini plays two roles, both through llm.client.generate():
  1. Program author   (Condition a: free-text DSL, Condition b: JSON AST)
  2. Step executor    (structured JSON constrained to the step's declared output type)
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional

from pydantic import ValidationError

from . import ast_nodes as A
from .checker import MAX_RETRIES, check, show
from .diagnostics import Diagnostic, PipeLangError
from .parser import parse

LLM = Callable[..., Any]          # signature of llm.client.generate


def _default_llm() -> LLM:
    from .llm.client import generate
    return generate


# ====================================================================== schemas
def type_schema(t: A.TypeExpr, types: dict[str, A.TypeDecl]) -> dict:
    """PipeLang type -> JSON Schema (sent to Gemini as response_schema)."""
    if isinstance(t, A.EnumType):
        return {"type": "string", "enum": list(t.values)}
    if isinstance(t, A.ListType):
        return {"type": "array", "items": type_schema(t.item, types)}
    builtin = {"Text": "string", "Int": "integer", "Bool": "boolean"}
    if t.name in builtin:
        return {"type": builtin[t.name]}
    decl = types[t.name]
    return {
        "type": "object",
        "properties": {f.name: type_schema(f.type, types) for f in decl.fields},
        "required": [f.name for f in decl.fields],
    }


def conforms(v: Any, t: A.TypeExpr, types: dict[str, A.TypeDecl]) -> bool:
    """Runtime check that a value Gemini returned really has the declared type."""
    if isinstance(t, A.EnumType):
        return isinstance(v, str) and v in t.values
    if isinstance(t, A.ListType):
        return isinstance(v, list) and all(conforms(x, t.item, types) for x in v)
    if t.name == "Text":
        return isinstance(v, str)
    if t.name == "Int":
        return isinstance(v, int) and not isinstance(v, bool)
    if t.name == "Bool":
        return isinstance(v, bool)
    decl = types[t.name]
    return isinstance(v, dict) and all(f.name in v and conforms(v[f.name], f.type, types) for f in decl.fields)


# ====================================================================== executor
@dataclass
class Trace:
    events: list[dict] = field(default_factory=list)
    prompt_tokens: int = 0
    output_tokens: int = 0

    def add(self, **kw):
        self.events.append(kw)


class _Return(Exception):
    def __init__(self, value):
        self.value = value


STEP_SYSTEM = (
    "You are one step in a typed LLM pipeline. Perform the step described by its name "
    "on the given inputs and answer ONLY with JSON matching the required schema."
)


class Executor:
    def __init__(self, prog: A.Program, llm: Optional[LLM] = None, trace: Optional[Trace] = None):
        self.prog = prog
        self.llm = llm or _default_llm()
        self.trace = trace or Trace()
        self.types = {d.name: d for d in prog.decls if isinstance(d, A.TypeDecl)}
        self.steps = {d.name: d for d in prog.decls if isinstance(d, A.StepDecl)}
        self.pipelines = {d.name: d for d in prog.decls if isinstance(d, A.PipelineDecl)}

    # ---- values
    def atom(self, a: A.Atom, env: dict) -> Any:
        if isinstance(a, (A.StringLit, A.IntLit, A.BoolLit)):
            return a.value
        if isinstance(a, A.Var):
            return env[a.name]
        v = env[a.base]
        for p in a.path:
            v = v[p]
        return v

    def cond(self, c: A.Condition, env: dict) -> bool:
        if isinstance(c, A.And):
            return all(self.cond(o, env) for o in c.operands)
        if isinstance(c, A.Or):
            return any(self.cond(o, env) for o in c.operands)
        if isinstance(c, A.Not):
            return not self.cond(c.operand, env)
        if isinstance(c, A.Truthy):
            return bool(self.atom(c.value, env))
        l, r = self.atom(c.left, env), self.atom(c.right, env)
        return {"==": l == r, "!=": l != r, "<": l < r, "<=": l <= r, ">": l > r, ">=": l >= r}[c.op]

    # ---- one LLM step
    def call(self, c: A.Call, retry: Optional[int], env: dict) -> Any:
        step = self.steps[c.step]
        inputs = {p.name: self.atom(a, env) for p, a in zip(step.params, c.args)}
        schema = type_schema(step.returns, self.types)
        params = ", ".join(f"{p.name}" for p in step.params)
        prompt = (f"Step: {step.name}({params})\n"
                  f"Inputs (JSON): {json.dumps(inputs, ensure_ascii=False)}\n"
                  f"Return the step's output as JSON.")
        attempts = 1 + (retry or 0)
        last = ""
        for i in range(attempts):
            p = prompt if i == 0 else prompt + f"\n(Attempt {i + 1}; previous output was invalid: {last})"
            r = self.llm(p, system=STEP_SYSTEM, response_schema=schema, tag=f"exec:{step.name}")
            self.trace.prompt_tokens += r.prompt_tokens
            self.trace.output_tokens += r.output_tokens
            try:
                value = json.loads(r.text)
            except json.JSONDecodeError as e:
                last = f"not JSON ({e.msg})"
                continue
            if conforms(value, step.returns, self.types):
                self.trace.add(step=step.name, inputs=inputs, output=value, attempts=i + 1, cached=r.cached)
                return value
            last = "output did not match the declared type"
        raise PipeLangError([Diagnostic(
            phase="runtime", error_code="E200_STEP_OUTPUT_INVALID",
            message=f"Step `{step.name}` did not return a valid {show(step.returns)} "
                    f"after {attempts} attempt(s): {last}.",
            hint="Increase the call's `retry` budget or simplify the output type.")])

    # ---- statements
    def block(self, body: list[A.Stmt], env: dict) -> None:
        env = dict(env)
        for s in body:
            if isinstance(s, A.Let):
                env[s.name] = (self.call(s.value, s.retry, env) if isinstance(s.value, A.Call)
                               else self.atom(s.value, env))
            elif isinstance(s, A.CallStmt):
                self.call(s.call, s.retry, env)
            elif isinstance(s, A.If):
                self.block(s.then_body if self.cond(s.condition, env) else s.else_body, env)
            else:
                raise _Return(self.atom(s.value, env))

    def run(self, pipeline: Optional[str], inputs: dict) -> Any:
        if pipeline is None:
            if len(self.pipelines) != 1:
                raise ValueError(f"Choose a pipeline: {', '.join(self.pipelines)}")
            pipeline = next(iter(self.pipelines))
        pipe = self.pipelines[pipeline]
        missing = [p.name for p in pipe.params if p.name not in inputs]
        if missing:
            raise ValueError(f"Missing input(s) for `{pipe.name}`: {', '.join(missing)}")
        try:
            self.block(pipe.body, {p.name: inputs[p.name] for p in pipe.params})
        except _Return as r:
            return r.value
        return None


def execute(prog: A.Program, inputs: dict, pipeline: Optional[str] = None,
            llm: Optional[LLM] = None) -> tuple[Any, Trace]:
    """Run a *verified* program. Refuses to run anything the checker rejects."""
    diags = check(prog)
    if diags:
        raise PipeLangError(diags)
    ex = Executor(prog, llm)
    return ex.run(pipeline, inputs), ex.trace


# ====================================================================== generation
GEN_SYSTEM = """You write programs in PipeLang, a small typed language for LLM pipelines.

Grammar summary:
  type Name { field: Type, ... }                 # record type
  step name(param: Type, ...) -> Type            # one LLM call with a typed signature
  pipeline name(param: Type, ...) -> Type { ... } # the workflow
Types: Text, Int, Bool, Enum["a","b"], List[Type], or a declared record type.
Statements inside a pipeline:
  let x = step(args) retry N      # N between 0 and 3; `retry N` is optional
  step(args) retry N
  if condition { ... } else { ... }   # braces required; else optional
  return value
Conditions: ==, !=, <, <=, >, >= ; and, or, not ; parentheses.
Values: variables, field access like s.sentiment, "double-quoted strings", integers, true, false.
Rules: calls can NOT be nested (bind each call with let first); every step and type must be declared;
argument types must match the step's parameter types exactly; compare enums only with their declared values.

Example:
type Summary { text: Text, sentiment: Enum["positive", "neutral", "negative"] }
type Ticket { id: Text, priority: Int }
step summarize(doc: Text) -> Summary
step escalate(doc: Text, reason: Text) -> Ticket
pipeline triage(doc: Text) -> Text {
  let s = summarize(doc) retry 2
  if s.sentiment == "negative" {
    escalate(doc, s.text) retry 1
  }
  return s.text
}
"""

GEN_SYSTEM_A = GEN_SYSTEM + "\nAnswer with ONLY the PipeLang program text: no explanation, no markdown fences."
GEN_SYSTEM_B = GEN_SYSTEM + "\nAnswer with the program's abstract syntax tree as JSON matching the given schema."


def gemini_ast_schema() -> dict:
    """The Canonical AST's JSON Schema, adapted to what Gemini's structured output accepts.

    Gemini rejects recursive schemas ("ref loops") unless every loop passes through an optional
    property or a possibly-empty array. The AST is recursive (If -> statements -> If, Not -> Condition),
    so properties that reference other nodes are made optional here; Pydantic still enforces the full
    model when the JSON is hydrated, so nothing is weakened on our side. Source spans, defaults,
    titles and the discriminator keyword are dropped; `kind` stays required on every node.
    """
    import copy

    def has_ref(x) -> bool:
        if isinstance(x, dict):
            return "$ref" in x or any(has_ref(v) for v in x.values())
        if isinstance(x, list):
            return any(has_ref(v) for v in x)
        return False

    def walk(x):
        if isinstance(x, list):
            return [walk(v) for v in x]
        if not isinstance(x, dict):
            return x
        x = {("anyOf" if k == "oneOf" else k): walk(v) for k, v in x.items()
             if k not in ("discriminator", "default", "title", "minItems")}
        if "const" in x:
            x["enum"] = [x.pop("const")]
        props = x.get("properties")
        if isinstance(props, dict):
            props.pop("span", None)
            req = set(x.get("required", [])) | ({"kind"} if "kind" in props else set())
            x["required"] = [k for k in props if k in req and (k == "kind" or not has_ref(props[k]))]
        return x

    return walk(copy.deepcopy(A.Program.model_json_schema()))


def _strip_fences(text: str) -> str:
    m = re.search(r"```[a-zA-Z]*\n(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip()


@dataclass
class Attempt:
    source: str
    diagnostics: list[Diagnostic]


@dataclass
class GenResult:
    condition: str
    program: Optional[A.Program]
    attempts: list[Attempt]
    prompt_tokens: int = 0
    output_tokens: int = 0

    @property
    def ok(self) -> bool:
        return self.program is not None


def _hydrate(text: str, condition: str) -> A.Program:
    """Text from Gemini -> Canonical AST, raising PipeLangError on failure."""
    if condition == "a":
        return parse(_strip_fences(text))
    try:
        return A.Program.model_validate_json(_strip_fences(text))
    except ValidationError as e:
        first = e.errors()[0]
        raise PipeLangError([Diagnostic(
            phase="syntax", error_code="E020_SCHEMA_INVALID",
            message=f"JSON AST does not match the schema at {'/'.join(map(str, first['loc']))}: {first['msg']}.",
            hint="Emit JSON that validates against the Canonical AST schema.")]) from None


def _feedback(diags: list[Diagnostic]) -> str:
    return json.dumps([d.model_dump(include={"phase", "error_code", "message", "hint", "line", "column"})
                       for d in diags], indent=1)


def generate_program(request: str, condition: Literal["a", "b"] = "a",
                     max_retries: int = 0, llm: Optional[LLM] = None) -> GenResult:
    """English request -> verified Canonical AST.

    condition "a": Gemini writes PipeLang text, our parser builds the AST.
    condition "b": Gemini writes JSON constrained to the AST schema (response_schema).
    max_retries > 0 turns on the repair loop (Condition c): structured diagnostics
    are sent back to Gemini, at most MAX_RETRIES times.
    """
    llm = llm or _default_llm()
    max_retries = min(max_retries, MAX_RETRIES)
    system = GEN_SYSTEM_A if condition == "a" else GEN_SYSTEM_B
    schema = gemini_ast_schema() if condition == "b" else None
    res = GenResult(condition=condition, program=None, attempts=[])
    prompt = f"Write a PipeLang program for this request:\n{request}"

    for i in range(max_retries + 1):
        r = llm(prompt, system=system, response_schema=schema, tag=f"gen:{condition}:try{i}")
        res.prompt_tokens += r.prompt_tokens
        res.output_tokens += r.output_tokens
        try:
            prog = _hydrate(r.text, condition)
            diags = check(prog)
        except PipeLangError as e:
            diags = e.diagnostics
            prog = None
        res.attempts.append(Attempt(source=_strip_fences(r.text), diagnostics=diags))
        if not diags:
            res.program = prog
            return res
        prompt = (f"Write a PipeLang program for this request:\n{request}\n\n"
                  f"Your previous answer was:\n{_strip_fences(r.text)}\n\n"
                  f"The PipeLang compiler rejected it with these diagnostics:\n{_feedback(diags)}\n"
                  f"Return a corrected program.")
    return res
