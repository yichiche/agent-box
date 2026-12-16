# /pr-merge-triage reference

Schemas and rubrics for the judgment files. `triage.py` validates all of them.

## Split → `/tmp/pr-N-split.json`

Written after `--manifest` and `--excerpt`, for every PR. Judge the feature and
the model, not files.

- **Feature**: a behavior a reviewer can accept or reject alone. A second
  projection, hardware path, or kernel is another feature. Two files for the
  same behavior are one.
- **Tested model**: one the PR reports accuracy, performance, or a model-level
  test for. The named one is `model`; the rest are `also_models`.
- **Simple model**: guarded only so new behavior does not reach it. Goes in
  `simple_models` only if all hold: it calls a helper the first model uses, the
  model-file change is a few dozen lines, the PR adds no test for it.
  Otherwise `also_models`.
- `suggestions` are sentences. First: the one feature on the one model. Each
  extra feature or model gets its own later sentence. A simple model stays with
  the PR that owns the helper (say so in one sentence).
- The 800-line / 3-area gate is a backstop. For one feature on one model that
  is still too big, say what to cut. Do not answer with a file tree.

```json
{
  "feature": "Fuse the quant into the entry norm.",
  "model": "the model named in the benchmark",
  "also_features": ["The decode projection"],
  "also_models": ["A second model with its own accuracy test"],
  "simple_models": [{"name": "A guarded model", "why": "Same helper, few dozen lines, no new test."}],
  "suggestions": [
    "First PR: the entry fold on the benchmark model, with that path's check.",
    "Then: the other projections on that same model.",
    "Then: the second model on its own, with its own tests."
  ]
}
```

One feature, one model, inside the gate: empty `also_*`, `simple_models`,
`suggestions`. The script rejects a second feature/model with no suggestion and
a simple-model entry with an empty `why`.

## Code-path → `/tmp/pr-N-code-path.json`

Do not guess `nvidia_behavior_identical`: `true` only when the value trace shows
original outputs unchanged; `"unproven"` otherwise (fails Affected Scope).

```json
{
  "conclusion": "can_merge",
  "common_path_changed": true,
  "nvidia_execution_identical": false,
  "nvidia_interface_identical": false,
  "nvidia_behavior_identical": true,
  "hardware_scope": "gfx950",
  "hardware_scope_detail": "gfx950 / MI355 only (is_gfx95_supported())",
  "guard_contains_new_behavior": true,
  "summary": "NVIDIA keeps its original outputs and alignment assertion.",
  "owner_action": ""
}
```

- `conclusion`: `can_merge` | `cannot_merge`. Not used to pass/fail any row.
- `hardware_scope`: `all_backends` | `all_amd` | `aiter` | `gfx950` | `gfx94` | `other`.
- `guard_contains_new_behavior` false (AMD Guard fails) also needs `guard_line`
  (PR-head `path:line` outside the guard), `guard_why` (which hardware it
  reaches), `guard_action` (the change that puts it under the guard).
- `nvidia_behavior_identical` not `true` (Affected Scope fails) also needs
  `owner_action`, `nvidia_diff_line` (PR-head `path:line` that changes NVIDIA
  behavior), `nvidia_diff_why` (one sentence).
- The owner comment prints each failed row as Line / Why / Fix; the two fixes
  stay separate even if one edit satisfies both.

## Test seam → `/tmp/pr-N-test-seam.json`

```json
{
  "official_pass": true,
  "official_evidence": "unittest covers the change; one scenario per function; asserts check the result; no shared server; file under 500s.",
  "official_action": "",
  "conclusion": "mixed",
  "changed_behavior": "For an unaligned prefix, snapshot ring keys before project_qk stores over them, then recompress the crossing group.",
  "correct_seam": "_forward_impl",
  "missing_test": "Call _forward_impl with an unaligned prefix and assert the stored compressed key."
}
```

`official_pass` true only when every contribution-guide item holds; `no_test`
means false. `official_action` (the concrete test change) is required when
false; `official_evidence` is printed on the row. `conclusion`: `complete` |
`mixed` | `past_the_seam` | `reimplements` | `no_test`. Anything but `complete`
still needs `missing_test` naming the production interface, the trigger, and
the observable result.

## PR body → `/tmp/pr-N-prose.json`

Score **Motivation only** from `triage.py N --excerpt`. Ignore tables, images,
checklists, merge boilerplate.

The reader knows this is a GPU fix, not AOTriton, SDPA, `head_dim`, or function
names. The first sentence states what the user sees (wrong output, crash, named
error) and where (GPU or software version). One claim per sentence; the subject
is the failure, not the author. No "This PR", "We", "in order to", or a benefit
opening; no "aims to / leverage / robust / seamless / comprehensive / utilize /
delve" as the point.

| Score | Motivation |
|---|---|
| 10 | First sentence has result + place. Each later sentence is one technical cause. |
| 9 | As 10, one extra name in the first sentence that the result does not need. |
| 8 | Result + GPU/version first. One later sentence long but one claim. |
| 7 | Facts present; first sentence is only jargon, the failure is in a later sentence. |
| 6 | Reader must re-read to connect machine and symptom. |
| 5 | One sentence stacks cause, design, benefit. |
| 4 | Opens with a goal; fault comes later. |
| 3 | Opens with a goal; fault is only a benefit word. |
| 2 | AI filler, no concrete fault. |
| 1 | Missing, or does not say what failed. |

Pass is 7+. `score` is an integer; `evidence` is the reason without the number
(the report prints `Score N/10`); `action` is required below 7 and is a full
Motivation the owner can paste, with the user-visible result first.

```json
{
  "score": 6,
  "evidence": "GPU, wrong output, and crash are present but a reader must re-read to connect them.",
  "action": "On gfx1250, image decode is wrong on ROCm 10.0 and crashes after denoise on ROCm 10.1.\nAOTriton's flash and mem_efficient SDPA backends fail when head_dim > 256."
}
```

Score 9 example: "On gfx1250, image decode is wrong on ROCm 10.0 and crashes after denoise on
ROCm 10.1. / AOTriton's flash and mem_efficient SDPA backends fail when head_dim
> 256. / ROCm 10.0 (AOTriton 0.13.50) returns wrong values and no error. / ROCm
10.1 (0.14.50) raises hipErrorProfilerNotInitialized."
Score 3 example: "This PR aims to improve VAE robustness on next-generation AMD GPUs by
leveraging the math SDPA backend."

## Calibration

`python3 triage.py --calibrate` locks Affected Scope and AMD Guard apart:

| Example | Affected Scope | AMD Guard |
|---|---|---|
| `examples/39575-code-path.json` | PASS | PASS |
| `examples/scope-only-code-path.json` | FAIL | PASS |
| `examples/guard-only-code-path.json` | PASS | FAIL |
| `examples/both-differ-code-path.json` | FAIL | FAIL, distinct line / reason / fix |
| `examples/aiter-import-code-path.json` | PASS | FAIL, AITER import only |

PR 39575 is the live case: guard is `gfx950`, coverage is `mixed` (recompress
tests step past `_forward_impl`) and Unit Test Quality still passes because
`official_pass` is true. `examples/39575-test-seam.json` sits beside these.
