"""PipeLang MCP server: lets Gemini CLI (or any MCP client, e.g. Claude) use PipeLang as tools.

    python -m pipelang.mcp_server            # stdio transport (what Gemini CLI launches)

Tools
  pipelang_reference  language guide + error codes, so the model can write PipeLang itself
  list_examples       the example programs shipped in examples/
  parse_program       source -> Canonical AST (JSON) or syntax diagnostics
  check_program       parse + semantic verification -> ok / diagnostics + a signature summary
  graph_program       verified program -> Graphviz DOT data-flow DAG
  run_program         verify, then execute on Gemini (rejected programs spend 0 tokens)
  generate_program    English request -> Gemini writes PipeLang -> verify (+ repair loop)

Every tool takes the program either as `source` (text) or `file` (path to a .pipe file).
Errors come back in the same {phase, error_code, message, hint, line, column} format the
CLI and the repair loop use. Nothing is printed to stdout: on stdio, stdout is the protocol.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from . import ast_nodes as A
from .checker import check
from .diagnostics import Diagnostic, PipeLangError
from .parser import parse

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"

# Tests swap this for a fake LLM so nothing hits Gemini. None = the real client (llm/client.py).
LLM_OVERRIDE = None

mcp = MCPServer(
    name="pipelang",
    title="PipeLang",
    instructions=(
        "PipeLang is a typed DSL for LLM pipelines. Before writing a program, call pipelang_reference. "
        "Always call check_program before run_program: run_program refuses unverified programs, and "
        "check_program costs no Gemini tokens. When a check fails, fix the program using each "
        "diagnostic's error_code and hint, then check again."
    ),
)

READ_ONLY = ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=False)
SPENDS_TOKENS = ToolAnnotations(readOnlyHint=False, idempotentHint=False, openWorldHint=True)


# ---------------------------------------------------------------- helpers
def _source(source: Optional[str], file: Optional[str]) -> str:
    if (source is None) == (file is None):
        raise ToolError("Pass exactly one of `source` (program text) or `file` (path to a .pipe file).")
    if source is not None:
        return source
    path = Path(file).expanduser()
    if not path.is_absolute() and not path.exists():
        path = ROOT / path          # allow "examples/01_triage.pipe" from any working directory
    if path.suffix != ".pipe":
        raise ToolError(f"`file` must be a .pipe file, got {path.name}")
    if not path.is_file():
        raise ToolError(f"File not found: {file}")
    return path.read_text()


def _diags(diags: list[Diagnostic], source: Optional[str] = None) -> list[dict]:
    out = []
    for d in diags:
        item = d.model_dump(exclude_none=True)
        item["rendered"] = d.render(source)
        out.append(item)
    return out


def _verify(source: str) -> tuple[Optional[A.Program], list[Diagnostic]]:
    try:
        prog = parse(source)
    except PipeLangError as e:
        return None, e.diagnostics
    return prog, check(prog)


def _show_type(t: A.TypeExpr) -> str:
    if isinstance(t, A.EnumType):
        return "Enum[" + ", ".join(f'"{v}"' for v in t.values) + "]"
    if isinstance(t, A.ListType):
        return f"List[{_show_type(t.item)}]"
    return t.name


def _summary(prog: A.Program) -> dict[str, Any]:
    """Signatures only: what a model needs to call run_program correctly."""
    def sig(d) -> str:
        params = ", ".join(f"{p.name}: {_show_type(p.type)}" for p in d.params)
        ret = f" -> {_show_type(d.returns)}" if d.returns is not None else ""
        return f"{d.name}({params}){ret}"
    return {
        "types": [d.name for d in prog.decls if d.kind == "type_decl"],
        "steps": [sig(d) for d in prog.decls if d.kind == "step_decl"],
        "pipelines": [sig(d) for d in prog.decls if d.kind == "pipeline_decl"],
    }


def _rejected(diags: list[Diagnostic], source: Optional[str], **extra) -> dict[str, Any]:
    phases = sorted({d.phase for d in diags})
    return {"ok": False, "status": "rejected", "phases": phases,
            "error_count": len(diags), "diagnostics": _diags(diags, source), **extra}


def _gemini_error(e: Exception) -> ToolError:
    """Turn a Google auth/API failure into a message the agent can act on."""
    name = type(e).__name__
    msg = str(e).splitlines()[0][:400] if str(e) else name
    hint = ""
    if name == "DefaultCredentialsError":
        hint = " Fix: run `gcloud auth application-default login`, then restart the CLI."
    elif "404" in msg or "NOT_FOUND" in msg:
        hint = " Fix: check GEMINI_MODEL and GOOGLE_CLOUD_LOCATION (gemini-3.5-flash needs `global`, `us` or `eu`)."
    elif "403" in msg or "PERMISSION_DENIED" in msg:
        hint = " Fix: enable the Vertex AI API (`gcloud services enable aiplatform.googleapis.com`) and check billing."
    return ToolError(f"Gemini call failed ({name}): {msg}.{hint}")


# ---------------------------------------------------------------- tools
@mcp.tool(annotations=READ_ONLY, structured_output=True)
def pipelang_reference() -> dict[str, Any]:
    """The PipeLang language guide: syntax, types, rules, an example program and every error code.
    Call this before writing PipeLang."""
    from .runtime import GEN_SYSTEM
    readme = (ROOT / "README.md").read_text() if (ROOT / "README.md").exists() else ""
    codes = []
    for line in readme.splitlines():
        if line.startswith("| E") or line.startswith("| E0"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) >= 2:
                codes.append({"code": cells[0], "meaning": cells[1]})
    return {"guide": GEN_SYSTEM, "error_codes": codes, "max_retry": 3}


@mcp.tool(annotations=READ_ONLY, structured_output=True)
def list_examples(include_source: bool = False) -> dict[str, Any]:
    """List the example programs in examples/. 01-04 are valid; 90-92 show syntax errors;
    95-98 show semantic errors. Set include_source=true to get each program's text."""
    items = []
    for p in sorted(EXAMPLES.glob("*.pipe")):
        text = p.read_text()
        first = text.splitlines()[0] if text else ""
        item = {"file": f"examples/{p.name}",
                "description": first.lstrip("# ").strip() if first.startswith("#") else ""}
        if include_source:
            item["source"] = text
        items.append(item)
    return {"examples": items}


@mcp.tool(annotations=READ_ONLY, structured_output=True)
def parse_program(source: Optional[str] = None, file: Optional[str] = None) -> dict[str, Any]:
    """Parse a PipeLang program into its Canonical AST (syntax only, no type checking).
    Give the program as `source` text or a `file` path."""
    src = _source(source, file)
    try:
        prog = parse(src)
    except PipeLangError as e:
        return _rejected(e.diagnostics, src)
    return {"ok": True, "status": "parsed", "ast": prog.model_dump(mode="json", exclude_none=True)}


@mcp.tool(annotations=READ_ONLY, structured_output=True)
def check_program(source: Optional[str] = None, file: Optional[str] = None) -> dict[str, Any]:
    """Verify a PipeLang program: syntax, types, names, data flow, enums and retry budgets.
    Costs no Gemini tokens. Returns the step/pipeline signatures when it passes, or
    diagnostics (error_code, message, hint, line, column) when it is rejected."""
    src = _source(source, file)
    prog, diags = _verify(src)
    if diags:
        return _rejected(diags, src)
    return {"ok": True, "status": "verified", **_summary(prog)}


@mcp.tool(annotations=READ_ONLY, structured_output=True)
def graph_program(source: Optional[str] = None, file: Optional[str] = None,
                  pipeline: Optional[str] = None) -> dict[str, Any]:
    """Compile a verified PipeLang program to a Graphviz DOT data-flow diagram.
    `pipeline` picks one when the program declares several."""
    from .graph import to_dot
    src = _source(source, file)
    prog, diags = _verify(src)
    if diags:
        return _rejected(diags, src)
    try:
        dot = to_dot(prog, pipeline)
    except (KeyError, ValueError) as e:
        raise ToolError(f"Could not graph pipeline: {e}") from None
    return {"ok": True, "status": "graphed", "dot": dot}


@mcp.tool(annotations=SPENDS_TOKENS, structured_output=True)
def run_program(inputs: dict[str, Any], source: Optional[str] = None, file: Optional[str] = None,
                pipeline: Optional[str] = None) -> dict[str, Any]:
    """Verify, then execute a PipeLang pipeline. Each step runs on Gemini with its declared return
    type as the response schema. A program that fails verification is rejected before any Gemini
    call (0 tokens). `inputs` maps each pipeline parameter to its value,
    e.g. {"doc": "My order arrived broken."}."""
    from .runtime import execute
    src = _source(source, file)
    prog, diags = _verify(src)
    if diags:
        return _rejected(diags, src, tokens={"prompt": 0, "output": 0})
    try:
        result, trace = execute(prog, inputs, pipeline, llm=LLM_OVERRIDE)
    except PipeLangError as e:       # E200_STEP_OUTPUT_INVALID etc.
        return {"ok": False, "status": "runtime_error", "diagnostics": _diags(e.diagnostics, src)}
    except (ValueError, KeyError) as e:   # missing inputs, unknown pipeline, Gemini not configured
        raise ToolError(str(e)) from None
    except Exception as e:                # Google auth / API errors
        raise _gemini_error(e) from None
    return {
        "ok": True, "status": "executed", "result": result,
        "trace": [{k: e.get(k) for k in ("step", "inputs", "output", "attempts", "cached")}
                  for e in trace.events],
        "tokens": {"prompt": trace.prompt_tokens, "output": trace.output_tokens},
    }


@mcp.tool(annotations=SPENDS_TOKENS, structured_output=True)
def generate_program(request: str, condition: Literal["a", "b"] = "a", retries: int = 0,
                     inputs: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Have Gemini write a PipeLang program for an English request, then verify it.
    condition "a": Gemini writes PipeLang text; "b": Gemini writes the JSON AST (response_schema).
    retries (0-3) turns on the repair loop: diagnostics go back to Gemini to fix its program.
    If `inputs` is given and the program verifies, it is also executed."""
    from .runtime import execute
    from .runtime import generate_program as gen
    try:
        res = gen(request, condition=condition, max_retries=max(0, retries), llm=LLM_OVERRIDE)
    except (ValueError, KeyError) as e:   # e.g. Gemini credentials not configured
        raise ToolError(str(e)) from None
    except Exception as e:                # Google auth / API errors
        raise _gemini_error(e) from None
    attempts = [{"source": a.source,
                 "diagnostics": _diags(a.diagnostics, a.source if condition == "a" else None)}
                for a in res.attempts]
    out: dict[str, Any] = {
        "ok": res.ok, "status": "verified" if res.ok else "rejected", "condition": condition,
        "attempts": attempts,
        "generation_tokens": {"prompt": res.prompt_tokens, "output": res.output_tokens},
    }
    if not res.ok:
        return out
    out["source"] = res.attempts[-1].source
    out.update(_summary(res.program))
    if inputs is not None:
        try:
            result, trace = execute(res.program, inputs, llm=LLM_OVERRIDE)
            out["run"] = {"ok": True, "result": result,
                          "tokens": {"prompt": trace.prompt_tokens, "output": trace.output_tokens}}
        except PipeLangError as e:
            out["run"] = {"ok": False, "diagnostics": _diags(e.diagnostics)}
        except (ValueError, KeyError) as e:
            out["run"] = {"ok": False, "error": str(e)}
        except Exception as e:
            out["run"] = {"ok": False, "error": str(_gemini_error(e))}
    return out


@mcp.resource("pipelang://examples/{name}", mime_type="text/plain")
def example_resource(name: str) -> str:
    """An example .pipe program by file name, e.g. 01_triage.pipe."""
    path = EXAMPLES / name
    if path.suffix != ".pipe" or not path.is_file():
        raise ToolError(f"No example named {name}")
    return path.read_text()


def main() -> None:
    mcp.run()          # stdio


if __name__ == "__main__":
    main()
