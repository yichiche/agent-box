---
name: ci-triage
description: >-
  Fast CI-only decision for a PR: look at the current CI and pick one action —
  fix code, merge main, or re-run (plus approve CI / wait when that is the real
  answer). One script call gathers the facts; no code review, no history.
  Use when the user says '/ci-triage', asks "what do I do about this red CI",
  "re-run or fix?", or pastes a PR or Actions URL and wants the next step.
  For the deep write-up (resolution tables, root-cause tree, worked lookups)
  use /ci-analysis. For the review of the diff use /pr-merge-triage.
category: deliver
---

# /ci-triage — what do I do about this CI?

Only the **current** CI of the PR head. Output is one action:

| Action | When |
|---|---|
| `fix code` | a failing test is in the PR's own diff, or touches code the PR changed; or a static check (title / lint) is red |
| `merge main` | the branch conflicts, or #17050 says main already fixed the failing test and the PR is behind |
| `re-run` | known flake on main (`N% fail`), infra / GPU busy / timeout, or unrelated backend |
| `approve CI` | every test was skipped: draft, no `run-ci` label, head not approved (`/tag-and-rerun-ci`) |
| `wait` | checks still running, or main fails it 100% (a re-run cannot clear it) |

## Run

```bash
python3 ~/agent-box/skills/ci/ci-triage/ci_triage.py N          # number or PR URL
python3 ~/agent-box/skills/ci/ci-triage/ci_triage.py N --repo ROCm/aiter
```

About 10–20 s. It does, in parallel: classify every red check (root / static /
cascade / rollup), read the root job logs for the failed test file and first
error, look each up in the main-CI tracking issue (sgl-project/sglang#17050,
`known_failure.py`), measure how far behind main the branch is, and check
whether the PR touches the failing test file. Root rows are sorted nvidia → amd →
npu → mlx → xpu → musa → cpu.

## What you add (the script cannot)

Only for rows whose Action is `?`, and for any `merge main` / `re-run` row you
are about to act on:

1. **Signature match** — does the job's error match main's recorded signature
   (`known_failure.py <test>.py` prints it)? A different error in the same file
   is a different problem.
2. **PR scope** — does the PR change the code under that test? If yes the
   answer is `fix code` however well the signature matches.

Do not read more than the one failing log. Do not search issues unless a `?` row
remains after those two checks; one `gh search issues` with the most distinctive
term, then decide.

## Reply

Exactly the script's header line, the Action, and the table, with `?` rows
resolved. No cascade or rollup jobs, no changed-file list, no history. If a
cascade job was linked by the user, one sentence: it never ran tests; the root
is `<job>`.

Then the one command to execute the action, when there is one:

- `re-run`: `gh run rerun <RUN_ID> --failed --repo <repo>` (ask first unless the
  user said to).
- `merge main`: `/pr-conflict-fix` for conflicts, otherwise
  `gh pr update-branch <N> --repo <repo>`.
- `approve CI`: add the `run-ci` label, then a maintainer comments
  `/tag-and-rerun-ci`.

## Not here

- Watching many PRs on a schedule, auto re-run policy, dashboard: `/pr-ci-watch`.
- Full report with resolution table and worked lookups: `/ci-analysis`.
- Whether the diff is correct or worth reviewing: `/pr-merge-triage`,
  `/sglang-pr-review`.
