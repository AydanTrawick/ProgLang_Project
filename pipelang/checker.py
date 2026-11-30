"""Semantic analyzer (Phase 2): Canonical AST in, list of Diagnostics out.

The checker only ever sees the Canonical AST, so it treats programs from our
parser (Condition a) and from Gemini's JSON (Condition b) identically.

What it verifies, before a single token is spent:
  * every type name used is declared (or built in: Text, Int, Bool)
  * no duplicate type / step / pipeline / parameter / variable names
  * every called step exists and gets the right number of arguments
  * every argument's type fits the step's declared parameter type
    (this is the data-flow edge check: output of step A -> input of step B)
  * variables are defined before use; field accesses exist on the record type
  * comparisons are well typed; string literals compared with an Enum must be
    one of its values; < <= > >= only on Int; bare conditions must be Bool
  * `retry N` is between 0 and MAX_RETRIES
  * `return` values match the pipeline's declared return type
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

from . import ast_nodes as A
from .diagnostics import Diagnostic, PipeLangError

BUILTINS = {"Text", "Int", "Bool"}
MAX_RETRIES = 3


@dataclass(frozen=True)
class StrLit:
    """Type of a string literal; it fits Text, and fits an Enum if it is one of its values."""
    value: str


Ty = Union[A.NamedType, A.EnumType, A.ListType, StrLit]


def show(t: Optional[Ty]) -> str:
    if t is None:
        return "?"
    if isinstance(t, StrLit):
        return f'"{t.value}"'
    if isinstance(t, A.NamedType):
        return t.name
    if isinstance(t, A.EnumType):
        return "Enum[" + ", ".join(f'"{v}"' for v in t.values) + "]"
    return f"List[{show(t.item)}]"


def assignable(src: Ty, dst: Ty) -> bool:
    """Can a value of type `src` flow into a slot of type `dst`?"""
    if isinstance(src, StrLit):
        if isinstance(dst, A.EnumType):
            return src.value in dst.values
        return isinstance(dst, A.NamedType) and dst.name == "Text"
    if isinstance(dst, A.NamedType) and dst.name == "Text" and isinstance(src, A.EnumType):
        return True                                      # every enum value is text
    if isinstance(src, A.NamedType) and isinstance(dst, A.NamedType):
        return src.name == dst.name
    if isinstance(src, A.EnumType) and isinstance(dst, A.EnumType):
        return set(src.values) <= set(dst.values)
    if isinstance(src, A.ListType) and isinstance(dst, A.ListType):
        return assignable(src.item, dst.item)
    return False


def _is(t: Optional[Ty], name: str) -> bool:
    return isinstance(t, A.NamedType) and t.name == name


class Checker:
    def __init__(self, prog: A.Program):
        self.prog = prog
        self.diags: list[Diagnostic] = []
        self.types: dict[str, A.TypeDecl] = {}
        self.steps: dict[str, A.StepDecl] = {}
        self.pipelines: dict[str, A.PipelineDecl] = {}

    # ------------------------------------------------------------ helpers
    def err(self, code: str, msg: str, hint: Optional[str] = None, node: Optional[A.Node] = None):
        sp = getattr(node, "span", None)
        self.diags.append(Diagnostic(phase="semantic", error_code=code, message=msg, hint=hint,
                                     line=sp.line if sp else None, column=sp.column if sp else None))

    def check_type_expr(self, t: A.TypeExpr) -> None:
        if isinstance(t, A.NamedType):
            if t.name not in BUILTINS and t.name not in self.types:
                known = ", ".join(sorted(BUILTINS | set(self.types)))
                self.err("E101_UNKNOWN_TYPE", f"Unknown type `{t.name}`.",
                         f"Declare it with `type {t.name} {{ ... }}` or use one of: {known}.", t)
        elif isinstance(t, A.EnumType):
            if len(set(t.values)) != len(t.values):
                self.err("E102_DUPLICATE_ENUM_VALUE", "Enum has duplicate values.",
                         "Each Enum value must be unique.", t)
        else:
            self.check_type_expr(t.item)

    def field_type(self, base_ty: Ty, path: list[str], node: A.Node) -> Optional[Ty]:
        t: Optional[Ty] = base_ty
        for name in path:
            if not (isinstance(t, A.NamedType) and t.name in self.types):
                self.err("E121_NOT_A_RECORD", f"Can't read field `.{name}` from a value of type {show(t)}.",
                         "Only declared record types (`type X { ... }`) have fields.", node)
                return None
            decl = self.types[t.name]
            f = next((f for f in decl.fields if f.name == name), None)
            if f is None:
                fields = ", ".join(f.name for f in decl.fields)
                self.err("E122_UNKNOWN_FIELD", f"Type `{decl.name}` has no field `{name}`.",
                         f"Available fields: {fields}.", node)
                return None
            t = f.type
        return t

    def atom_type(self, a: A.Atom, env: dict[str, Ty]) -> Optional[Ty]:
        if isinstance(a, A.StringLit):
            return StrLit(a.value)
        if isinstance(a, A.IntLit):
            return A.NamedType(name="Int")
        if isinstance(a, A.BoolLit):
            return A.NamedType(name="Bool")
        name = a.name if isinstance(a, A.Var) else a.base
        if name not in env:
            self.err("E120_UNDEFINED_VARIABLE", f"Variable `{name}` is used before it is defined.",
                     "Bind it first with `let` or add it as a pipeline parameter.", a)
            return None
        if isinstance(a, A.Var):
            return env[name]
        return self.field_type(env[name], a.path, a)

    # ------------------------------------------------------------ calls
    def call_type(self, c: A.Call, retry: Optional[int], env: dict[str, Ty], node: A.Node) -> Optional[Ty]:
        if retry is not None and not (0 <= retry <= MAX_RETRIES):
            self.err("E130_RETRY_LIMIT", f"`retry {retry}` exceeds the budget of {MAX_RETRIES}.",
                     f"Use a retry count between 0 and {MAX_RETRIES}.", node)
        step = self.steps.get(c.step)
        if step is None:
            what = "a pipeline, not a step" if c.step in self.pipelines else "not declared"
            known = ", ".join(sorted(self.steps)) or "none"
            self.err("E110_UNKNOWN_STEP", f"`{c.step}` is {what}.",
                     f"Declare it with `step {c.step}(...) -> Type`. Known steps: {known}.", c)
            for a in c.args:
                self.atom_type(a, env)
            return None
        if len(c.args) != len(step.params):
            sig = ", ".join(f"{p.name}: {show(p.type)}" for p in step.params)
            self.err("E111_ARITY", f"`{c.step}` takes {len(step.params)} argument(s) but got {len(c.args)}.",
                     f"Signature: {c.step}({sig}).", c)
        for a, p in zip(c.args, step.params):
            at = self.atom_type(a, env)
            if at is not None and not assignable(at, p.type):
                self.err("E112_ARG_TYPE_MISMATCH",
                         f"`{c.step}` expects `{p.name}: {show(p.type)}` but got {show(at)}.",
                         f"Pass a value of type {show(p.type)}; the data flowing into `{c.step}` has the wrong shape.",
                         a if a.span else c)
        return step.returns

    # ------------------------------------------------------------ conditions
    def check_cond(self, c: A.Condition, env: dict[str, Ty]) -> None:
        if isinstance(c, (A.And, A.Or)):
            for o in c.operands:
                self.check_cond(o, env)
        elif isinstance(c, A.Not):
            self.check_cond(c.operand, env)
        elif isinstance(c, A.Truthy):
            t = self.atom_type(c.value, env)
            if t is not None and not _is(t, "Bool"):
                self.err("E143_CONDITION_NOT_BOOL", f"Condition has type {show(t)}, not Bool.",
                         "Compare it explicitly, e.g. `x == \"value\"`.", c.value)
        else:
            lt, rt = self.atom_type(c.left, env), self.atom_type(c.right, env)
            if lt is None or rt is None:
                return
            if c.op in ("<", "<=", ">", ">="):
                if not (_is(lt, "Int") and _is(rt, "Int")):
                    self.err("E142_ORDERING_NOT_INT",
                             f"`{c.op}` needs Int on both sides, got {show(lt)} and {show(rt)}.",
                             "Use == or != for text, enums and booleans.", c)
                return
            for lit, other in ((lt, rt), (rt, lt)):
                if isinstance(lit, StrLit) and isinstance(other, A.EnumType):
                    if lit.value not in other.values:
                        self.err("E141_NOT_AN_ENUM_VALUE",
                                 f'"{lit.value}" is not a possible value of {show(other)}.',
                                 "This branch can never run. Use one of the declared values.", c)
                    return
            if not (assignable(lt, rt) or assignable(rt, lt)):
                self.err("E140_INCOMPARABLE",
                         f"Can't compare {show(lt)} with {show(rt)}.",
                         "Both sides of == / != must have compatible types.", c)

    # ------------------------------------------------------------ statements
    def check_block(self, body: list[A.Stmt], env: dict[str, Ty], pipe: A.PipelineDecl) -> None:
        env = dict(env)                       # lets inside a block are local to it
        for s in body:
            if isinstance(s, A.Let):
                if s.name in env:
                    self.err("E123_REDEFINED_VARIABLE", f"`{s.name}` is already defined.",
                             "Pick a new name; PipeLang variables are bound once.", s)
                if isinstance(s.value, A.Call):
                    t = self.call_type(s.value, s.retry, env, s)
                else:
                    if s.retry is not None:
                        self.err("E131_RETRY_ON_VALUE", "`retry` only applies to step calls.", None, s)
                    t = self.atom_type(s.value, env)
                if t is not None:
                    env[s.name] = t
            elif isinstance(s, A.CallStmt):
                self.call_type(s.call, s.retry, env, s)
            elif isinstance(s, A.If):
                self.check_cond(s.condition, env)
                self.check_block(s.then_body, env, pipe)
                self.check_block(s.else_body, env, pipe)
            else:
                t = self.atom_type(s.value, env)
                if pipe.returns is not None and t is not None and not assignable(t, pipe.returns):
                    self.err("E150_RETURN_TYPE_MISMATCH",
                             f"Pipeline `{pipe.name}` returns {show(pipe.returns)} but this returns {show(t)}.",
                             f"Return a value of type {show(pipe.returns)}.", s)

    # ------------------------------------------------------------ top level
    def run(self) -> list[Diagnostic]:
        seen: dict[str, str] = {}
        for d in self.prog.decls:
            if d.name in seen or d.name in BUILTINS:
                self.err("E100_DUPLICATE_DECLARATION", f"`{d.name}` is declared more than once.",
                         "Every type, step and pipeline needs a unique name.", d)
                continue
            seen[d.name] = d.kind
            {"type_decl": self.types, "step_decl": self.steps, "pipeline_decl": self.pipelines}[d.kind][d.name] = d

        for t in self.types.values():
            names = [f.name for f in t.fields]
            if len(set(names)) != len(names):
                self.err("E103_DUPLICATE_FIELD", f"Type `{t.name}` has a duplicate field.", None, t)
            for f in t.fields:
                self.check_type_expr(f.type)
        for s in self.steps.values():
            self._check_params(s)
            self.check_type_expr(s.returns)
        for p in self.pipelines.values():
            self._check_params(p)
            if p.returns is not None:
                self.check_type_expr(p.returns)
            self.check_block(p.body, {q.name: q.type for q in p.params}, p)
        return self.diags

    def _check_params(self, d: Union[A.StepDecl, A.PipelineDecl]) -> None:
        names = [p.name for p in d.params]
        if len(set(names)) != len(names):
            self.err("E104_DUPLICATE_PARAM", f"`{d.name}` has duplicate parameter names.", None, d)
        for p in d.params:
            self.check_type_expr(p.type)


def check(prog: A.Program) -> list[Diagnostic]:
    """Return all semantic diagnostics (empty list = verified)."""
    return Checker(prog).run()


def verify(prog: A.Program) -> A.Program:
    """Raise PipeLangError if the program has semantic errors; otherwise return it."""
    diags = check(prog)
    if diags:
        raise PipeLangError(diags)
    return prog
