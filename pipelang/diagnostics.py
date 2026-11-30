"""Structured diagnostics: the single error format for every phase.

The same shape is used for syntax errors (Phase 1), semantic errors
(Phase 2), and the feedback sent to Gemini in the repair loop (Phase 5).
"""
from typing import Literal, Optional

from pydantic import BaseModel


class Diagnostic(BaseModel):
    phase: Literal["syntax", "semantic", "runtime"]
    error_code: str            # stable machine-readable code, e.g. "E001_UNEXPECTED_TOKEN"
    message: str               # human-readable explanation
    hint: Optional[str] = None  # how to fix it
    line: Optional[int] = None
    column: Optional[int] = None

    def render(self, source: Optional[str] = None) -> str:
        loc = f" at line {self.line}, col {self.column}" if self.line else ""
        out = f"[{self.phase}:{self.error_code}]{loc}: {self.message}"
        if source and self.line:
            src_line = source.splitlines()[self.line - 1]
            out += f"\n    {src_line}\n    {' ' * (self.column - 1)}^"
        if self.hint:
            out += f"\n  hint: {self.hint}"
        return out


class PipeLangError(Exception):
    def __init__(self, diagnostics: list[Diagnostic]):
        self.diagnostics = diagnostics
        super().__init__("; ".join(d.message for d in diagnostics))
