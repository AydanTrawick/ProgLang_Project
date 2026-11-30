# PipeLang: a typed DSL for LLM pipelines

Gemini proposes a pipeline, and PipeLang verifies it before any tokens are spent.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                      # 14 tests should pass
```

## Phase 1 demo commands
```bash
python -m pipelang parse examples/01_triage.pipe           # Canonical AST (JSON)
python -m pipelang parse examples/02_extract_classify.pipe --tree   # raw parse tree
python -m pipelang parse examples/91_syntax_nested_call.pipe        # syntax error + hint
```

## Layout
| Path | What it is | Owner |
|---|---|---|
| `pipelang/grammar.lark` | EBNF grammar (Lark, LALR(1)) | A |
| `pipelang/ast_nodes.py` | Canonical AST (Pydantic). The contract for Conditions (a) and (b) | A + B |
| `pipelang/parser.py` | Text → parse tree → AST, plus syntax diagnostics | A |
| `pipelang/diagnostics.py` | `{phase, error_code, message, hint}`, used by every phase | B |
| `pipelang/llm/client.py` | Gemini on Vertex with a disk cache and token log | B |
| `examples/` | 3 valid programs, 3 syntax errors, 1 semantic error (for Phase 2) | A |

## Language design decisions (rationale for the slides)
1. **LALR(1) parser.** Lark refuses to build an LALR table for an ambiguous grammar, so the grammar is unambiguous by construction.
2. **No nested calls (`b(a(x))` is rejected).** Every LLM call must be bound with `let`. That makes every edge in the data-flow DAG named and type-checkable, and it maps 1:1 onto the Graphviz diagram.
3. **Braces required for `if`/`else`.** This removes the dangling-else ambiguity.
4. **Precedence `not` > `and` > `or`** is encoded in the grammar layers, not resolved by a tiebreak rule.
5. **`retry N` belongs to the call site, not the step.** The same step can get different retry budgets in different pipelines, and Phase 2 caps N ≤ 3.
6. **Discriminated AST (`kind` on every node).** Gemini's JSON (Condition b) can be validated straight into the same models the parser produces.
7. **One diagnostic format for all phases.** Syntax errors already use the structure that the repair loop will send back to Gemini.

## Error codes (syntax)
| Code | Meaning |
|---|---|
| E001_UNEXPECTED_TOKEN | Generic unexpected token (lists the expected tokens) |
| E002_INVALID_CHARACTER | A character that isn't in the language (e.g. `'`) |
| E003_UNEXPECTED_EOF | Missing `}` or `)` |
| E010_NESTED_CALL | `b(a(x))` |
| E011_MISSING_ARROW | Step declared with no `-> Type` |
| E013_RETRY_NEEDS_INT | `retry` with no number |
| E014_IF_NEEDS_BRACES | `if x then ...` |
| E015_SINGLE_EQUALS | `if x = "a"` |

## Vertex AI setup (Person B)
```bash
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT=your-project-id
export GOOGLE_CLOUD_LOCATION=us-central1
export GEMINI_MODEL=<current Flash model ID from the Vertex AI docs>
python -m pipelang.llm.client      # smoke test: the 2nd call should print cached: True
```
Add `.llm_cache/` and `logs/` to `.gitignore` if you don't want to commit them. Committing the cache does make the benchmark reproducible for graders, though.
