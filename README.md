# PipeLang: a typed DSL for LLM pipelines

Gemini proposes a pipeline, and PipeLang verifies it before any tokens are spent.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                      # 62 tests should pass (offline, no Gemini needed)
```

## Phase 1 demo commands
```bash
python -m pipelang parse examples/01_triage.pipe           # Canonical AST (JSON)
python -m pipelang parse examples/02_extract_classify.pipe --tree   # raw parse tree
python -m pipelang parse examples/91_syntax_nested_call.pipe        # syntax error + hint
```

## Phase 2 demo commands (vertical slice for Dec 1)
```bash
python -m pipelang check examples/01_triage.pipe                  # OK: verified
python -m pipelang check examples/95_semantic_type_mismatch.pipe  # REJECTED: Summary passed where Invoice expected
python -m pipelang graph examples/01_triage.pipe -o out/triage.dot   # Graphviz DAG (+ .png if `dot` is installed)
python -m pipelang run   examples/01_triage.pipe --input doc="My order arrived broken and support ignored me."
python -m pipelang run   examples/95_semantic_type_mismatch.pipe --input doc=x   # rejected, 0 tokens spent

# English -> Gemini writes PipeLang -> verify -> run
python -m pipelang gen "Summarize a customer email; if the sentiment is negative, open an escalation ticket" \
    --input doc="My order arrived broken and support ignored me."
python -m pipelang gen "..." --condition b      # Gemini emits the JSON AST via response_schema
python -m pipelang gen "..." --retries 3        # repair loop (Condition c)
```
`--input name=value` takes plain text, JSON (`n=5`, `flag=true`), or `@file.txt`.

## Antigravity CLI connector (MCP server)
PipeLang runs as an MCP server, so Antigravity CLI (`agy`, which replaced Gemini CLI) or any MCP
client can write, verify and run pipelines through tools.

```bash
source .venv/bin/activate && pip install -r requirements.txt     # Python 3.10+
gcloud auth application-default login --project YOUR_PROJECT_ID  # Vertex AI credentials (ADC)
gcloud services enable aiplatform.googleapis.com --project YOUR_PROJECT_ID
python scripts/setup_antigravity_mcp.py --project YOUR_PROJECT_ID  # writes .agents/mcp_config.json
agy                                                               # from the repo root, then type /mcp
```
`/mcp` should show **pipelang** as active with 7 tools. Legacy Gemini CLI users: `.gemini/settings.json`
has the equivalent config.

| Tool | What it does | Gemini tokens |
|---|---|---|
| `pipelang_reference` | Language guide + every error code, so Gemini can write PipeLang itself | 0 |
| `list_examples` | The programs in `examples/` | 0 |
| `parse_program` | Source → Canonical AST, or syntax diagnostics | 0 |
| `check_program` | Full verification; returns signatures or diagnostics with hints | 0 |
| `graph_program` | Verified program → Graphviz DOT | 0 |
| `run_program` | Verify, then execute on Gemini (rejected programs spend 0 tokens) | yes |
| `generate_program` | English → Gemini writes PipeLang → verify, with the repair loop (`retries` 0–3) | yes |

Every tool takes `source` (program text) or `file` (a `.pipe` path, e.g. `examples/01_triage.pipe`).
Try: *"Write a PipeLang pipeline that summarizes a review and flags it if it mentions a refund. Check it, fix any errors, then run it on: 'I want my money back.'"*

Notes:
- `.agents/mcp_config.json` holds machine-specific paths, so it's gitignored. Re-run the setup script after moving the repo or recreating the venv.
- Defaults: model `gemini-3.5-flash`, location `global` (gemini-2.5-flash was retired on Vertex AI in Oct 2026; 3.5 Flash is served from `global`, `us` and `eu`, not `us-central1`).
- Google auth/API failures come back as readable tool errors with a fix hint (e.g. "run `gcloud auth application-default login`").
- Other MCP clients use the same command: `python -m pipelang.mcp_server` (stdio), started from the repo root.
- Tests: `tests/test_mcp_server.py` drives every tool through the real MCP protocol with a fake Gemini (offline).

## Layout
| Path | What it is | Owner |
|---|---|---|
| `pipelang/grammar.lark` | EBNF grammar (Lark, LALR(1)) | A |
| `pipelang/ast_nodes.py` | Canonical AST (Pydantic). The contract for Conditions (a) and (b) | A + B |
| `pipelang/parser.py` | Text → parse tree → AST, plus syntax diagnostics | A |
| `pipelang/diagnostics.py` | `{phase, error_code, message, hint}`, used by every phase | B |
| `pipelang/checker.py` | Semantic analyzer: types, names, data-flow edges, enums, retry budget | B |
| `pipelang/runtime.py` | Executor (each step runs on Gemini with `response_schema` = its return type) and program generation for Conditions (a)/(b)/(c) | B |
| `pipelang/graph.py` | Compiles a verified pipeline to a Graphviz DAG | B |
| `pipelang/llm/client.py` | Gemini on Vertex with a disk cache and token log | B |
| `pipelang/mcp_server.py` | MCP server: PipeLang tools for Antigravity CLI / Gemini CLI | B |
| `scripts/setup_antigravity_mcp.py` | Writes `.agents/mcp_config.json` for `agy` | B |
| `examples/` | 3 valid programs, 3 syntax errors (90–92), 4 semantic errors (95–98) | A |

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

## Error codes (semantic)
| Code | Meaning |
|---|---|
| E100_DUPLICATE_DECLARATION | Two types/steps/pipelines share a name |
| E101_UNKNOWN_TYPE | Type not declared and not Text/Int/Bool |
| E102_DUPLICATE_ENUM_VALUE / E103_DUPLICATE_FIELD / E104_DUPLICATE_PARAM | Duplicates inside a declaration |
| E110_UNKNOWN_STEP | Calling a step that doesn't exist |
| E111_ARITY | Wrong number of arguments |
| E112_ARG_TYPE_MISMATCH | Output of one step doesn't fit the next step's input (the core data-flow check) |
| E120_UNDEFINED_VARIABLE | Used before `let` (branch-local lets don't leak) |
| E121_NOT_A_RECORD / E122_UNKNOWN_FIELD | Bad field access, e.g. a hallucinated `s.mood` |
| E123_REDEFINED_VARIABLE | `let` the same name twice |
| E130_RETRY_LIMIT | `retry N` outside 0..3 (cost guardrail) |
| E131_RETRY_ON_VALUE | `retry` on something that isn't a call |
| E140_INCOMPARABLE | `==`/`!=` between incompatible types |
| E141_NOT_AN_ENUM_VALUE | Comparing an Enum to a value it can never have (dead branch) |
| E142_ORDERING_NOT_INT | `<`, `>` etc. on non-Int |
| E143_CONDITION_NOT_BOOL | Bare condition that isn't Bool |
| E150_RETURN_TYPE_MISMATCH | Returned value doesn't match the pipeline's declared type |
| E020_SCHEMA_INVALID (syntax) | Condition (b) JSON didn't validate against the AST schema |
| E200_STEP_OUTPUT_INVALID (runtime) | A step's Gemini output never matched its type within its retry budget |

## Gemini API key fallback (no GCP billing)
```bash
export GEMINI_API_KEY=<key from aistudio.google.com>
export GEMINI_MODEL=gemini-3.5-flash
python -m pipelang.llm.client
```
Used only when `GOOGLE_CLOUD_PROJECT` is unset; Vertex AI remains the default.

## Vertex AI setup (Person B)
```bash
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT=your-project-id
export GOOGLE_CLOUD_LOCATION=global
export GEMINI_MODEL=gemini-3.5-flash
python -m pipelang.llm.client      # smoke test: the 2nd call should print cached: True
```
Add `.llm_cache/` and `logs/` to `.gitignore` if you don't want to commit them. Committing the cache does make the benchmark reproducible for graders, though.
