---
name: pr-merge-triage
description: >-
  Automated pre-review gate for a PR into sgl-project/sglang. Use when the
  user says '/pr-merge-triage', asks whether a PR is ready for human review,
  or wants a checklist that tells the PR owner exactly which requirements
  failed. Leaves the full review feedback (owner comment, code-path canvas,
  unit-test review). A pass means a human may start reading the code; it never
  approves a merge and never prints LGTM. One PR adds one feature and tests it
  on one model. This folder also contains /pr-code-path and /pr-test-seam.
  CI is not judged here: use /ci-triage.
category: deliver
---

# /pr-merge-triage — automated pre-review

`pr-code-path/` and `pr-test-seam/` are part of this skill. Run scripts from
this folder. Schemas, the Split rules, and the PR-body rubric are in
[REFERENCE.md](REFERENCE.md); open it only for the step that needs it.

Verdicts: `BLOCKED — SPLIT FIRST`, `BLOCKED — REQUIREMENTS FAILED`,
`BLOCKED — AUTOMATION INCOMPLETE`, `READY FOR HUMAN REVIEW`. The last means
only that a person may now read the implementation. Never write `MERGE`,
`LGTM`, or `approve`. A failing row is something the owner must fix.

**CI is out of scope.** Red or pending CI never changes a verdict here. For
"re-run, merge main, or fix?" run `/ci-triage N`.

## Procedure

The chat reply is the final script output and nothing else. Do not paste the
manifest, excerpt, code-path report, or test-seam report.

```bash
# 1. Shape + split (no gh, no git diff, no code-path review)
python3 triage.py N --shape
python3 triage.py N --manifest
python3 triage.py N --excerpt
# write /tmp/pr-N-split.json   (REFERENCE.md > Split)
python3 triage.py N --shape --split /tmp/pr-N-split.json
#   split plan rejected -> fix the JSON, re-run
#   BLOCKED — SPLIT FIRST -> stop, unless the user asked to continue
#   PROCEED -> step 2

# 2. Judgment files. Run the two analyses in parallel; each prints once.
python3 pr-code-path/path_cover.py N     # writes /tmp/pr-N-src/focus.md, the only prod code you read
python3 pr-test-seam/test_seam.py N      # no --json; prints the test body
#    Follow pr-code-path/SKILL.md and pr-test-seam/SKILL.md once per session.
#    Do not fetch the test diff, run gh/git diff/grep for callees, or edit triage.py.
#    Write /tmp/pr-N-code-path.json, /tmp/pr-N-test-seam.json (REFERENCE.md > JSON)
#    Score the PR body from the earlier --excerpt only -> /tmp/pr-N-prose.json

# 3. Canvas, then the only user-facing report
#    Canvas: ~/.cursor/projects/<workspace>/canvases/pr-N-code-path.canvas.tsx
#    Layout: Canvas section of pr-code-path/SKILL.md; read the canvas skill once.
#    If the user says "canvas not found", edit the .canvas.tsx; don't repeat the link.
python3 triage.py N \
  --code-path /tmp/pr-N-code-path.json \
  --test-seam /tmp/pr-N-test-seam.json \
  --prose /tmp/pr-N-prose.json
```

`N` is a PR number or GitHub pull URL. After `SPLIT FIRST` with "continue",
still run steps 2–3; the verdict stays `SPLIT FIRST` and the other rows are in
that report.

`BLOCKED — AUTOMATION INCOMPLETE` means a judgment file is missing or off
schema. Fix it and re-run step 3. Never fill a blocked row by hand or ack it.

## Who decides each row

| Check | Source | Fail means |
|---|---|---|
| One concern | split JSON; size is the backstop | more than one feature or tested model, or diff over 800 lines / 3 areas. Action is a high-level suggestion, not a file list |
| Affected Scope | code-path JSON | NVIDIA numerical results or original behavior not identical |
| AMD Guard | code-path JSON, plus AITER import | new behavior outside the claimed guard, or AITER imported under a scope other than `aiter` |
| Unit Test Quality | test-seam JSON | `official_pass` is false. Coverage other than `complete` does not fail the row |
| PR body | prose JSON | Motivation scores 6 or below |
| Accuracy evidence | PR body, when attention / MoE / quantization / a kernel changes | no accuracy number |
| Performance evidence | PR body, when a kernel file changes | no throughput, latency, or TTFT number |
| Flags | new `SGLANG_*` env bindings | default-off binding whose comment is missing or only names the platform |

Rules the table relies on:

- **Unit Test Quality** passes when the PR follows the contribution guide and
  `test/README.md`: a test exists for the fix or feature; stdlib `unittest`;
  one scenario per function; the name states the purpose; asserts can fail
  (`return True` does not count); tests clean up and are independent; small
  models, reused server, file under 500 s. Coverage (`mixed`, `past_the_seam`,
  `reimplements`, `no_test`) is recorded with `missing_test` and does not fail
  the row.
- **Flags**: a new `SGLANG_*` binding defaulting to `False`/empty passes only
  when the comment right above it states a user policy the code cannot infer
  (who sets it, when, the choice). A comment that only names the platform,
  AITER, ROCm, CUDA, or a gfx check fails; the fix is real hardware detection
  (`is_hip`, `use_aiter`, a gfx check) or a policy comment.
- **Affected Scope** passes when NVIDIA numerics and original behavior are
  identical, even if execution flow or the internal interface differ. Say that
  distinction. Do not call a change additive unless the code-path summary does.
- **AMD Guard** passes when `guard_contains_new_behavior` is true and, if AITER
  is imported, `hardware_scope` is `aiter`. It ignores `conclusion` and
  `nvidia_behavior_identical`. When both rows fail, give each its own line,
  reason, and fix. A hunk-level `is_hip` match is not a verdict; the
  `hardware_scope` string is.

## Not here

Whether the AMD math is right or every forward path was updated is
`/sglang-pr-review`, run only after this reports `READY FOR HUMAN REVIEW` and
`/pr-ci-watch` reports `CI clear`. CI itself: `/ci-triage`.
