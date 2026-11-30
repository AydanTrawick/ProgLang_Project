"""CLI for the live demo.

    python -m pipelang parse examples/01_triage.pipe          # AST as JSON
    python -m pipelang parse examples/01_triage.pipe --tree   # raw parse tree
"""
import argparse
import sys
from pathlib import Path

from .diagnostics import PipeLangError
from .parser import parse, parse_tree


def main() -> int:
    ap = argparse.ArgumentParser(prog="pipelang")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("parse", help="parse a .pipe file")
    p.add_argument("file")
    p.add_argument("--tree", action="store_true", help="show the raw parse tree instead of the AST")
    args = ap.parse_args()

    source = Path(args.file).read_text()
    try:
        if args.tree:
            print(parse_tree(source).pretty())
        else:
            print(parse(source).model_dump_json(indent=2))
        print(f"\nOK: {args.file} parsed successfully", file=sys.stderr)
        return 0
    except PipeLangError as e:
        for d in e.diagnostics:
            print(d.render(source), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
