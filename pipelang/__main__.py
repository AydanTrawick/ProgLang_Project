"""CLI for the live demo.

    python -m pipelang parse examples/01_triage.pipe          # AST as JSON
    python -m pipelang parse examples/01_triage.pipe --tree   # raw parse tree
    python -m pipelang check examples/95_semantic_type_mismatch.pipe   # semantic errors
    python -m pipelang graph examples/01_triage.pipe -o triage.dot     # Graphviz data-flow DAG
    python -m pipelang run   examples/01_triage.pipe --input doc="This product is broken..."
    python -m pipelang gen   "Summarize a support email and escalate it if the customer is angry" \\
                             --input doc="..." [--condition b] [--retries 3] [--save out.pipe]
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from .checker import check
from .diagnostics import PipeLangError
from .parser import parse, parse_tree


def _inputs(pairs: list[str]) -> dict:
    out = {}
    for p in pairs or []:
        k, _, v = p.partition("=")
        if v.startswith("@"):
            v = Path(v[1:]).read_text()
        try:
            out[k] = json.loads(v)          # numbers, booleans, JSON objects
        except json.JSONDecodeError:
            out[k] = v                      # plain text
    return out


def _render(diags, source=None) -> None:
    for d in diags:
        print(d.render(source), file=sys.stderr)


def _load_verified(path: str):
    source = Path(path).read_text()
    prog = parse(source)                    # raises syntax PipeLangError
    diags = check(prog)
    return source, prog, diags


def _print_run(result, trace) -> None:
    for e in trace.events:
        tag = " (cached)" if e["cached"] else ""
        tries = f", {e['attempts']} attempts" if e["attempts"] > 1 else ""
        print(f"  step {e['step']}{tag}{tries}\n    in : {json.dumps(e['inputs'], ensure_ascii=False)[:200]}"
              f"\n    out: {json.dumps(e['output'], ensure_ascii=False)[:300]}")
    print(f"\nresult: {json.dumps(result, ensure_ascii=False, indent=2)}")
    print(f"tokens: {trace.prompt_tokens} prompt + {trace.output_tokens} output")


def main() -> int:
    ap = argparse.ArgumentParser(prog="pipelang")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("parse", help="parse a .pipe file")
    p.add_argument("file")
    p.add_argument("--tree", action="store_true", help="show the raw parse tree instead of the AST")

    c = sub.add_parser("check", help="parse + semantic verification")
    c.add_argument("file")

    g = sub.add_parser("graph", help="compile a verified pipeline to a Graphviz DOT diagram")
    g.add_argument("file")
    g.add_argument("--pipeline")
    g.add_argument("-o", "--out", help="write .dot here (also renders .png if Graphviz is installed)")

    r = sub.add_parser("run", help="verify, then execute a pipeline on Gemini")
    r.add_argument("file")
    r.add_argument("--pipeline")
    r.add_argument("--input", action="append", default=[], help="name=value (value may be @file)")

    gen = sub.add_parser("gen", help="English request -> Gemini writes PipeLang -> verify -> (optionally) run")
    gen.add_argument("request")
    gen.add_argument("--condition", choices=["a", "b"], default="a",
                     help="a: Gemini writes DSL text (default); b: Gemini writes the JSON AST")
    gen.add_argument("--retries", type=int, default=0, help="repair-loop retries, max 3 (Condition c)")
    gen.add_argument("--input", action="append", default=[], help="if given, run the verified pipeline")
    gen.add_argument("--save", help="save the generated program to this .pipe file")

    args = ap.parse_args()
    source = Path(args.file).read_text() if getattr(args, "file", None) else None
    try:
        if args.cmd == "parse":
            source = Path(args.file).read_text()
            if args.tree:
                print(parse_tree(source).pretty())
            else:
                print(parse(source).model_dump_json(indent=2))
            print(f"\nOK: {args.file} parsed successfully", file=sys.stderr)
            return 0

        if args.cmd == "check":
            source, prog, diags = _load_verified(args.file)
            if diags:
                _render(diags, source)
                print(f"\nREJECTED: {len(diags)} semantic error(s) in {args.file}", file=sys.stderr)
                return 1
            print(f"OK: {args.file} verified (syntax + types + data flow)")
            return 0

        if args.cmd == "graph":
            from .graph import to_dot
            source, prog, diags = _load_verified(args.file)
            if diags:
                _render(diags, source)
                return 1
            dot = to_dot(prog, args.pipeline)
            if not args.out:
                print(dot)
                return 0
            Path(args.out).write_text(dot)
            print(f"wrote {args.out}")
            if shutil.which("dot"):
                png = str(Path(args.out).with_suffix(".png"))
                subprocess.run(["dot", "-Tpng", args.out, "-o", png], check=True)
                print(f"wrote {png}")
            return 0

        if args.cmd == "run":
            from .runtime import execute
            source, prog, diags = _load_verified(args.file)
            if diags:
                _render(diags, source)
                print("\nREJECTED before execution: no Gemini tokens spent.", file=sys.stderr)
                return 1
            print(f"OK: {args.file} verified. Executing on Gemini...\n")
            result, trace = execute(prog, _inputs(args.input), args.pipeline)
            _print_run(result, trace)
            return 0

        if args.cmd == "gen":
            from .runtime import execute, generate_program
            res = generate_program(args.request, condition=args.condition, max_retries=args.retries)
            for i, att in enumerate(res.attempts):
                print(f"--- attempt {i + 1} (condition {res.condition}) ---")
                print(att.source if res.condition == "a" else att.source[:1500])
                if att.diagnostics:
                    print()
                    _render(att.diagnostics, att.source if res.condition == "a" else None)
                    print()
            print(f"generation tokens: {res.prompt_tokens} prompt + {res.output_tokens} output")
            if not res.ok:
                print(f"\nREJECTED after {len(res.attempts)} attempt(s): nothing executed.", file=sys.stderr)
                return 1
            print("\nOK: Gemini's program passed syntax + semantic verification.")
            if args.save:
                Path(args.save).write_text(res.attempts[-1].source + "\n")
                print(f"saved {args.save}")
            if args.input:
                print("Executing...\n")
                result, trace = execute(res.program, _inputs(args.input))
                _print_run(result, trace)
            return 0
    except PipeLangError as e:
        _render(e.diagnostics, source)
        return 1
    except (ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
