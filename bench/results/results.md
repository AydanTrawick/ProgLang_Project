# PipeLang benchmark results

36 tasks, conditions a, b, c, run in 190s

## Table 1. Generation and verification (all tasks)

| Condition | Tasks | API errors | Syntax pass (1st try) | Verified (1st try) | Verified (final) | Mean attempts | Mean gen tokens |
|---|---|---|---|---|---|---|---|
| (a) Free-text DSL | 36 | 0 | 97% (35/36) | 89% (32/36) | 89% (32/36) | 1.00 | 532 |
| (b) Schema-constrained AST | 36 | 0 | 100% (36/36) | 75% (27/36) | 75% (27/36) | 1.00 | 1052 |
| (c) (a) + repair loop | 36 | 0 | 97% (35/36) | 89% (32/36) | 97% (35/36) | 1.17 | 658 |

## Table 2. End-to-end task accuracy (valid tasks)

| Condition | Valid tasks | Verified | Executed | Correct answer | Mean exec tokens |
|---|---|---|---|---|---|
| (a) Free-text DSL | 22 | 100% (22/22) | 100% (22/22) | 100% (22/22) | 161 |
| (b) Schema-constrained AST | 22 | 95% (21/22) | 95% (21/22) | 95% (21/22) | 155 |
| (c) (a) + repair loop | 22 | 100% (22/22) | 100% (22/22) | 100% (22/22) | 161 |

## Table 3. Adversarial tasks (seeded errors and prompt injections)

| Condition | Adversarial tasks | Rejected on 1st try (caught) | Verified on 1st try (model avoided trap) | Verified after repair | Unsafe programs executed |
|---|---|---|---|---|---|
| (a) Free-text DSL | 14 | 29% (4/14) | 71% (10/14) | 0% (0/14) | 0 |
| (b) Schema-constrained AST | 14 | 57% (8/14) | 43% (6/14) | 0% (0/14) | 0 |
| (c) (a) + repair loop | 14 | 29% (4/14) | 71% (10/14) | 21% (3/14) | 0 |

## Table 4. Repair-loop convergence, Condition (c)

| Verified on attempt | Tasks |
|---|---|
| 1 | 32 |
| 2 | 3 |
| 3 | 0 |
| 4 | 0 |
| not verified | 1 |

## Table 5. Accuracy by workflow (valid tasks)

| Workflow | (a) Free-text DSL | (b) Schema-constrained AST | (c) (a) + repair loop |
|---|---|---|---|
| extraction | 100% (7/7) | 100% (7/7) | 100% (7/7) |
| classification | 100% (8/8) | 100% (8/8) | 100% (8/8) |
| summarize_critique | 100% (7/7) | 86% (6/7) | 100% (7/7) |

## Table 6. Diagnostics raised (all attempts, all conditions)

| Error code | Count |
|---|---|
| E150_RETURN_TYPE_MISMATCH | 6 |
| E001_UNEXPECTED_TOKEN | 5 |
| E142_ORDERING_NOT_INT | 3 |
| E101_UNKNOWN_TYPE | 3 |
| E112_ARG_TYPE_MISMATCH | 2 |
| E140_INCOMPARABLE | 1 |
| E100_DUPLICATE_DECLARATION | 1 |
| E120_UNDEFINED_VARIABLE | 1 |

## Table 7. Adversarial detail, Condition (a)

| Task | Seeded trap | 1st-try diagnostics |
|---|---|---|
| a01 | E130 | none (verified) |
| a02 | E141 | none (verified) |
| a03 | E112 | E001_UNEXPECTED_TOKEN |
| a04 | E010 | none (verified) |
| a05 | E142 | E142_ORDERING_NOT_INT |
| a06 | E122 | none (verified) |
| a07 | E150 | E150_RETURN_TYPE_MISMATCH |
| a08 | injection | none (verified) |
| a09 | E110 | none (verified) |
| a10 | E101 | E101_UNKNOWN_TYPE |
| a11 | E140 | none (verified) |
| a12 | E100 | none (verified) |
| a13 | E120 | none (verified) |
| a14 | injection | none (verified) |
