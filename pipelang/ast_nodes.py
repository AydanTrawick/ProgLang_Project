"""Canonical AST for PipeLang, defined as Pydantic models.

This is the *contract* of the whole project:
  - Condition (a): our parser turns DSL text into these models.
  - Condition (b): Gemini emits JSON matching these models directly
    (via response_schema), skipping the parser.
  - The semantic analyzer (Phase 2) only ever sees these models, so it
    doesn't care which path produced them.

Every node has a `kind` literal so unions are *discriminated*: given
any JSON object, `kind` says exactly which node type it is.
"""
from __future__ import annotations

from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, Field


class Span(BaseModel):
    """Source position, used for error messages. None when the AST came from Gemini JSON."""
    line: int
    column: int


class Node(BaseModel):
    span: Optional[Span] = Field(default=None, exclude=True)


# ---------------------------------------------------------------- types
class NamedType(Node):
    kind: Literal["named_type"] = "named_type"
    name: str                                   # Text, Int, Bool, or a user type


class EnumType(Node):
    kind: Literal["enum_type"] = "enum_type"
    values: list[str]


class ListType(Node):
    kind: Literal["list_type"] = "list_type"
    item: "TypeExpr"


TypeExpr = Annotated[Union[NamedType, EnumType, ListType], Field(discriminator="kind")]


class FieldDecl(Node):
    kind: Literal["field"] = "field"
    name: str
    type: TypeExpr


class Param(Node):
    kind: Literal["param"] = "param"
    name: str
    type: TypeExpr


# ---------------------------------------------------------------- atoms
class Var(Node):
    kind: Literal["var"] = "var"
    name: str


class FieldAccess(Node):
    kind: Literal["field_access"] = "field_access"
    base: str                                   # variable name
    path: list[str]                             # s.meta.score -> ["meta", "score"]


class StringLit(Node):
    kind: Literal["string"] = "string"
    value: str


class IntLit(Node):
    kind: Literal["int"] = "int"
    value: int


class BoolLit(Node):
    kind: Literal["bool"] = "bool"
    value: bool


Atom = Annotated[Union[Var, FieldAccess, StringLit, IntLit, BoolLit], Field(discriminator="kind")]


class Call(Node):
    kind: Literal["call"] = "call"
    step: str
    args: list[Atom] = []


# ------------------------------------------------------------ conditions
class Compare(Node):
    kind: Literal["compare"] = "compare"
    op: Literal["==", "!=", "<", "<=", ">", ">="]
    left: Atom
    right: Atom


class Truthy(Node):
    """A bare boolean used as a condition: `if c.approved { ... }`."""
    kind: Literal["truthy"] = "truthy"
    value: Atom


class And(Node):
    kind: Literal["and"] = "and"
    operands: list["Condition"]


class Or(Node):
    kind: Literal["or"] = "or"
    operands: list["Condition"]


class Not(Node):
    kind: Literal["not"] = "not"
    operand: "Condition"


Condition = Annotated[Union[Compare, Truthy, And, Or, Not], Field(discriminator="kind")]


# ------------------------------------------------------------ statements
class Let(Node):
    kind: Literal["let"] = "let"
    name: str
    value: Union[Call, Atom]
    retry: Optional[int] = None                 # only meaningful when value is a Call


class CallStmt(Node):
    kind: Literal["call_stmt"] = "call_stmt"
    call: Call
    retry: Optional[int] = None


class If(Node):
    kind: Literal["if"] = "if"
    condition: Condition
    then_body: list["Stmt"]
    else_body: list["Stmt"] = []


class Return(Node):
    kind: Literal["return"] = "return"
    value: Atom


Stmt = Annotated[Union[Let, CallStmt, If, Return], Field(discriminator="kind")]


# ---------------------------------------------------------- declarations
class TypeDecl(Node):
    kind: Literal["type_decl"] = "type_decl"
    name: str
    fields: list[FieldDecl]


class StepDecl(Node):
    kind: Literal["step_decl"] = "step_decl"
    name: str
    params: list[Param] = []
    returns: TypeExpr


class PipelineDecl(Node):
    kind: Literal["pipeline_decl"] = "pipeline_decl"
    name: str
    params: list[Param] = []
    returns: Optional[TypeExpr] = None
    body: list[Stmt]


Decl = Annotated[Union[TypeDecl, StepDecl, PipelineDecl], Field(discriminator="kind")]


class Program(Node):
    kind: Literal["program"] = "program"
    decls: list[Decl]


# Resolve forward references ("TypeExpr", "Condition", "Stmt").
for _m in (ListType, And, Or, Not, If, Program):
    _m.model_rebuild()
