# PipeLang: a typed DSL for LLM pipelines

Gemini proposes a pipeline, and PipeLang verifies it before any tokens are spent.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                      # 46 tests should pass (offline, no Gemini needed)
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
export GEMINI_MODEL=gemini-2.5-flash
python -m pipelang.llm.client
```
Used only when `GOOGLE_CLOUD_PROJECT` is unset; Vertex AI remains the default.

## Vertex AI setup (Person B)
```bash
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT=your-project-id
export GOOGLE_CLOUD_LOCATION=us-central1
export GEMINI_MODEL=<current Flash model ID from the Vertex AI docs>
python -m pipelang.llm.client      # smoke test: the 2nd call should print cached: True
```
Add `.llm_cache/` and `logs/` to `.gitignore` if you don't want to commit them. Committing the cache does make the benchmark reproducible for graders, though.
