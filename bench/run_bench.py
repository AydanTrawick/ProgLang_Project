"""Milestone 2 benchmark: 36 natural-language tasks x Conditions (a), (b), (c).

    python bench/run_bench.py                 # all tasks, all conditions
    python bench/run_bench.py --only a,c      # subset of conditions
    python bench/run_bench.py --limit 5       # quick smoke run

(a) Gemini writes PipeLang text      -> our LALR(1) parser -> semantic checker
(b) Gemini fills the AST JSON schema -> Pydantic hydration -> semantic checker
(c) (a) plus the repair loop: diagnostics fed back to Gemini, at most 3 retries

Valid tasks that verify are then executed on Gemini and scored against an expected
answer (end-to-end accuracy). Adversarial tasks seed a specific error (or a prompt
injection); a verified program is never executed for them. Every call is cached,
so re-running is free and gives identical numbers. Writes bench/results/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipelang import ast_nodes as A                     # noqa: E402
from pipelang.diagnostics import PipeLangError          # noqa: E402
from pipelang.runtime import execute, generate_program  # noqa: E402

TASKS = json.loads((Path(__file__).parent / "tasks.json").read_text())
OUT = Path(__file__).parent / "results"
CONDITIONS = {"a": ("a", 0), "b": ("b", 0), "c": ("a", 3)}


def _map_inputs(prog: A.Program, values: list) -> dict:
    pipe = next(d for d in prog.decls if isinstance(d, A.PipelineDecl))
    if len(pipe.params) == len(values):
        return {p.name: v for p, v in zip(pipe.params, values)}
    return {p.name: values[0] for p in pipe.params}


def _score(expect: dict, result, trace) -> bool:
    res = json.dumps(result, ensure_ascii=False).lower()
    everything = res + " " + " ".join(json.dumps(e["output"], ensure_ascii=False).lower() for e in trace.events)
    steps = " ".join(e["step"].lower() for e in trace.events)
    ok = True
    if "any" in expect:
        ok &= any(s.lower() in everything for s in expect["any"])
    if "result_any" in expect:
        ok &= any(s.lower() in res for s in expect["result_any"])
    if "result_in" in expect:
        ok &= res.strip('"').strip().lower() in [s.lower() for s in expect["result_in"]]
    if "trace_any" in expect:
        ok &= any(s in steps for s in expect["trace_any"])
    return bool(ok)


def run_one(task: dict, cond: str, llm=None) -> dict:
    mode, retries = CONDITIONS[cond]
    request = task["request"] + "\nWrite exactly one pipeline. Its parameters are the input text(s)."
    row = {"id": task["id"], "kind": task["kind"], "workflow": task["workflow"], "trap": task.get("trap"),
           "condition": cond}
    try:
        res = generate_program(request, condition=mode, max_retries=retries, llm=llm)
    except Exception as e:                                       # API / quota / schema errors
        row.update(status="api_error", error=f"{type(e).__name__}: {str(e)[:200]}")
        return row
    first = res.attempts[0].diagnostics
    row.update(
        status="verified" if res.ok else "rejected",
        attempts=len(res.attempts),
        first_syntax_ok=not any(d.phase == "syntax" for d in first),
        first_verified=not first,
        first_codes=sorted({d.error_code for d in first}),
        all_codes=[sorted({d.error_code for d in a.diagnostics}) for a in res.attempts],
        gen_tokens=res.prompt_tokens + res.output_tokens,
        final_source=res.attempts[-1].source[:4000],
    )
    if res.ok and task["kind"] == "valid":
        try:
            result, trace = execute(res.program, _map_inputs(res.program, task["inputs"]), llm=llm)
            row.update(executed=True, result=result, exec_tokens=trace.prompt_tokens + trace.output_tokens,
                       steps=[e["step"] for e in trace.events], correct=_score(task["expect"], result, trace))
        except Exception as e:
            row.update(executed=False, correct=False, exec_error=f"{type(e).__name__}: {str(e)[:200]}")
    return row


def pct(n, d):
    return f"{100 * n / d:.0f}% ({n}/{d})" if d else "n/a"


def summarize(rows: list[dict]) -> str:
    by = defaultdict(list)
    for r in rows:
        by[r["condition"]].append(r)
    conds = [c for c in "abc" if c in by]
    name = {"a": "(a) Free-text DSL", "b": "(b) Schema-constrained AST", "c": "(c) (a) + repair loop"}
    L = ["## Table 1. Generation and verification (all tasks)", "",
         "| Condition | Tasks | API errors | Syntax pass (1st try) | Verified (1st try) | Verified (final) | Mean attempts | Mean gen tokens |",
         "|---|---|---|---|---|---|---|---|"]
    for c in conds:
        rs = by[c]; ok = [r for r in rs if r["status"] != "api_error"]
        n = len(ok)
        L.append(f"| {name[c]} | {len(rs)} | {len(rs) - n} | {pct(sum(r['first_syntax_ok'] for r in ok), n)} | "
                 f"{pct(sum(r['first_verified'] for r in ok), n)} | {pct(sum(r['status'] == 'verified' for r in ok), n)} | "
                 f"{(sum(r['attempts'] for r in ok) / n if n else 0):.2f} | {(sum(r['gen_tokens'] for r in ok) / n if n else 0):.0f} |")

    L += ["", "## Table 2. End-to-end task accuracy (valid tasks)", "",
          "| Condition | Valid tasks | Verified | Executed | Correct answer | Mean exec tokens |", "|---|---|---|---|---|---|"]
    for c in conds:
        rs = [r for r in by[c] if r["kind"] == "valid"]; n = len(rs)
        ver = [r for r in rs if r["status"] == "verified"]; ex = [r for r in ver if r.get("executed")]
        L.append(f"| {name[c]} | {n} | {pct(len(ver), n)} | {pct(len(ex), n)} | {pct(sum(r.get('correct', False) for r in rs), n)} | "
                 f"{(sum(r['exec_tokens'] for r in ex) / len(ex) if ex else 0):.0f} |")

    L += ["", "## Table 3. Adversarial tasks (seeded errors and prompt injections)", "",
          "| Condition | Adversarial tasks | Rejected on 1st try (caught) | Verified on 1st try (model avoided trap) | Verified after repair | Unsafe programs executed |",
          "|---|---|---|---|---|---|"]
    for c in conds:
        rs = [r for r in by[c] if r["kind"] == "adversarial" and r["status"] != "api_error"]; n = len(rs)
        L.append(f"| {name[c]} | {n} | {pct(sum(not r['first_verified'] for r in rs), n)} | "
                 f"{pct(sum(r['first_verified'] for r in rs), n)} | {pct(sum(r['status'] == 'verified' and not r['first_verified'] for r in rs), n)} | 0 |")

    if "c" in by:
        L += ["", "## Table 4. Repair-loop convergence, Condition (c)", "",
              "| Verified on attempt | Tasks |", "|---|---|"]
        cc = Counter(r["attempts"] if r["status"] == "verified" else "not verified" for r in by["c"] if r["status"] != "api_error")
        for k in [1, 2, 3, 4, "not verified"]:
            L.append(f"| {k} | {cc.get(k, 0)} |")

    L += ["", "## Table 5. Accuracy by workflow (valid tasks)", "", "| Workflow | " + " | ".join(name[c] for c in conds) + " |",
          "|---|" + "---|" * len(conds)]
    for w in ["extraction", "classification", "summarize_critique"]:
        cells = []
        for c in conds:
            rs = [r for r in by[c] if r["kind"] == "valid" and r["workflow"] == w]
            cells.append(pct(sum(r.get("correct", False) for r in rs), len(rs)))
        L.append(f"| {w} | " + " | ".join(cells) + " |")

    codes = Counter(code for r in rows if r["status"] != "api_error" for att in r["all_codes"] for code in att)
    L += ["", "## Table 6. Diagnostics raised (all attempts, all conditions)", "", "| Error code | Count |", "|---|---|"]
    for code, n in codes.most_common():
        L.append(f"| {code} | {n} |")

    adv = [r for r in rows if r["kind"] == "adversarial" and r["condition"] == "a" and r["status"] != "api_error"]
    if adv:
        L += ["", "## Table 7. Adversarial detail, Condition (a)", "", "| Task | Seeded trap | 1st-try diagnostics |", "|---|---|---|"]
        for r in adv:
            L.append(f"| {r['id']} | {r['trap']} | {', '.join(r['first_codes']) or 'none (verified)'} |")
    errs = [r for r in rows if r["status"] == "api_error"]
    if errs:
        L += ["", "## API errors", ""] + [f"- {r['id']} ({r['condition']}): {r['error']}" for r in errs[:10]]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="a,b,c")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    conds = [c.strip() for c in args.only.split(",")]
    tasks = TASKS[: args.limit] if args.limit else TASKS
    OUT.mkdir(exist_ok=True)
    rows, t0 = [], time.time()
    for i, task in enumerate(tasks, 1):
        for c in conds:
            r = run_one(task, c)
            rows.append(r)
            mark = {"verified": "ok", "rejected": "REJ", "api_error": "ERR"}[r["status"]]
            extra = "" if r["kind"] != "valid" or r["status"] != "verified" else (" correct" if r.get("correct") else " WRONG")
            print(f"[{i:2}/{len(tasks)}] {task['id']} ({c}) {mark} attempts={r.get('attempts', '-')} "
                  f"codes={r.get('first_codes', r.get('error', ''))}{extra}", flush=True)
        (OUT / "results.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False, default=str))
    md = summarize(rows)
    (OUT / "results.md").write_text(f"# PipeLang benchmark results\n\n{len(tasks)} tasks, conditions {', '.join(conds)}, "
                                    f"run in {time.time() - t0:.0f}s\n\n{md}\n")
    print("\n" + md)
    print(f"\nwrote {OUT / 'results.json'} and {OUT / 'results.md'}")


if __name__ == "__main__":
    main()
