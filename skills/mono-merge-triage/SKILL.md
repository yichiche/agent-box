---
name: mono-merge-triage
description: Summarize an sgl-project/sgl-amd-mono PR (AMD monokernel) as a bullet-point review with Pass/Fail/Pending per section - Scope, Accuracy, Test, Kernel replacement, E2E perf - plus caveats. Use when the user says "/mono-merge-triage", asks for a review summary of an amd-mono-kernel or sgl-amd-mono PR, or pastes a sgl-amd-mono PR link and wants the scope, accuracy, test, kernel and perf status.
category: review
---

# PR Review Summary for sgl-amd-mono (monokernel)

Turn one `sgl-project/sgl-amd-mono` PR into a short bullet-point review. Every number comes from the PR itself (body, comments, commits). Do not invent or round away a number the PR reports.

Input: a PR URL or number. Default repo: `sgl-project/sgl-amd-mono`. If the user gives a URL to another repo, use that repo.

## Step 1: Fetch the PR

Try `gh` first. Then fall back to the unauthenticated REST API, which works for public repos.

```powershell
gh pr view <N> --repo sgl-project/sgl-amd-mono --json number,title,body,state,mergedAt,headRefOid,url,author,commits,comments
```

If `gh` returns `HTTP 401` or `token is invalid`, do not stop. Use the REST API:

```powershell
$pr = Invoke-RestMethod -Uri "https://api.github.com/repos/sgl-project/sgl-amd-mono/pulls/<N>" -TimeoutSec 20
$comments = Invoke-RestMethod -Uri "https://api.github.com/repos/sgl-project/sgl-amd-mono/issues/<N>/comments" -TimeoutSec 20
```

`pr.body` is the PR description. `comments[].body` holds the test-result comments. If both fail, ask the user to paste the PR body, or run `gh auth refresh -h github.com`.

Read every comment, not only the last one. Results are often posted as comments first and then folded into the body.

## Step 2: Extract the facts

Collect these fields from the body and comments. Write `not reported` when the PR does not say.

**Scope**
- Model and checkpoint (for example `Qwen3.5-397B-A17B-FP8`), quant format (for example 128x128 block FP8), and what is refused (for example MXFP4).
- Decode widths covered (for example 1-8), TP sizes (for example TP4, TP8), GPU (for example MI355X).
- Explicitly not covered (other TPs, >8 rows, MTP, MI350X, and so on).

**Accuracy**
- Each benchmark: standard arm vs monokernel arm, with exact counts (for example `701/792`) and the paired test (McNemar p, or equivalent).
- Benchmarks that are not scored yet, or arms that are missing.
- Any local patch the numbers depend on that is not on the branch.

**Test**
- Unit tests: passed/failed counts and the commit they ran at.
- E2E or eager check tests: pass/fail, duration, check violations, and the widths they covered.

**Kernel replacement**
- One decode step, rank, batch size: total kernel count and total µs, standard vs monokernel.
- Per-work-item rows (for example GDN, GEMM, all-reduce, MoE, attention) with kernel count and µs on each side.

**E2E perf**
- Per TP and concurrency: standard tok/s, mono tok/s, change %, and TPOT if reported.
- The workload for each table (ISL/OSL, number of prompts). Flag any table that is not the headline workload.

## Step 3: Decide the verdict per section

Use one of these labels. Put it at the start of each section.

- `✅ Pass`: the PR reports the evidence and it meets the bar below.
- `❌ Fail`: a check failed, there are check violations, a test failed, or a metric regressed beyond noise.
- `⏳ Pending`: the section is required but the data is missing or not run yet.
- `➖ N/A`: the section does not apply to this PR.

Bars:
- **Scope**: Pass if the supported and refused cases are both stated.
- **Accuracy**: Pass if every reported benchmark has both arms and the difference is within noise (paired test not significant, or the monokernel arm is better). Fail if the monokernel arm is significantly worse. Pending if an arm is missing.
- **Test**: Pass if all reported test runs passed with zero violations.
- **Kernel replacement**: Pass if the mono step has fewer kernels and less total µs than the standard step, with the arithmetic shown.
- **E2E perf**: Pass if the headline concurrency points improve. Mark a concurrency point that is past the supported width as a regression-neutral result, not a win.

## Step 4: Check the arithmetic

Recompute every derived number before writing it.
- Change % = (mono - standard) / standard. For example, `233.03 / 192.61 = 1.210`, so `+21.0%`.
- Speedup ratio: say which metric you used. TPOT ratio (`4.98 / 4.07 = 1.22×`) and throughput ratio (`1.21×`) differ. Write the metric name next to the ratio.
- Kernel drop: `983 -> 565` kernels, `8860 -> 6863` µs is a `22.5%` time drop.

If a recomputed number disagrees with the PR, use the recomputed value and flag the difference in Caveats.

## Step 5: Write the summary

Use this format. Keep each bullet to one line when you can.

```
## PR #<N> review: <title>
<url> · <state> (<mergedAt date>) · head <short sha>

- **Scope:** <verdict>
  - <model, quant, widths, TP, GPU>
  - Refused: <what is refused>
  - Not covered: <list>
- **Accuracy:** <verdict>
  - <benchmark>: <standard> → <mono> (<test and p>)
  - <caveat on local patch or missing arm>
- **Test:** <verdict>
  - <unit test counts @ commit>
  - <eager/E2E test: result, duration, violations>
- **Kernel replacement:** <verdict>
  - Step at <bs>, rank <r>: <kernels> / <µs> → <kernels> / <µs> (<% drop>)
  - <per-work-item rows that changed most>
- **E2E perf:** <verdict>
  - TP<x>:
    - c=<c>: <change %> (<standard> → <mono> tok/s), TPOT <a> → <b> ms
  - TP<y>: ...
  - <note on any table with a different workload>

**Caveats**
- <local patch not on branch>
- <workload mismatch>
- <discrepancy between body and comments, if any>
- <post-merge follow-ups linked in the PR>
```

Rules for the summary:
- Use `→` between before and after values.
- Only show the TPOT columns when the PR reports TPOT.
- Put the overall verdict in the first line of each section. Do not add a separate overall verdict unless the user asks for one.
- Keep Caveats for things a reviewer must know. Do not repeat the Scope "Not covered" list there.

## Step 6: Flag conflicts and stale data

PR descriptions get edited after comments are posted. Check for this.
- If the body and a comment disagree on a number, use the body (it is usually newer) and add a Caveat that names both values and the source of each.
- If a comment says a benchmark is "not scored yet" but the body has the result, report the body value and note the conflict.
- Check the PR `updatedAt` or the last comment time against the merge time when it matters.

## Step 7: Do not post

Print the summary in chat. Do not comment on the PR, approve it, or edit the body unless the user explicitly asks. If they ask to post, use `gh pr comment <N> --repo <repo> --body-file <file>`.

## Worked example (PR #58, sgl-amd-mono)

Reference for the expected shape. Numbers come from the PR body and the Nov 16 comments.

```
## PR #58 review: [Feat] [MI355X] qwen35_a17b: Serve block-FP8 decode at TP4 and TP8
https://github.com/sgl-project/sgl-amd-mono/pull/58 · merged (2026-11-16) · head 3b9fec0

- **Scope:** ✅ Pass
  - Qwen3.5-397B-A17B-FP8, 128×128 block FP8, decode widths 1–8, TP4 and TP8, MI355X
  - Refused: MXFP4 (lands under `qwen35_a17b/mxfp4` later)
  - Not covered: TP other than 4/8, MI350X, MTP verify, decode steps wider than 8
- **Accuracy:** ✅ Pass
  - GSM8K: 0.945 → 0.97
  - GPQA Diamond: 88.51% (701/792) → 87.75% (695/792), McNemar p = 0.504
  - SWE-bench Verified (59): 40/59 → 44/59 resolved, McNemar p = 0.219
  - GPQA and SWE monokernel runs used a local mamba-cache fix that is not on the branch
- **Test:** ✅ Pass
  - qwen35 unit tests: 22 passed at 3b9fec0
  - TP4 eager check: 1 passed in 85s, zero check violations (widths 1, 3, 8)
  - TP8 eager check: 1 passed in 94s, zero check violations (widths 1, 3, 8)
- **Kernel replacement:** ✅ Pass
  - Step at bs=8, rank 0: 983 kernels / 8860 µs → 565 kernels / 6863 µs (−22.5% time)
  - GDN projections, conv, delta, norm, quant: 315 kernels / 1898.5 µs → 90 kernels / 770.1 µs
- **E2E perf:** ✅ Pass
  - TP4 (ISL 8192 / OSL 1024):
    - c=1: +21.0% (192.61 → 233.03 tok/s), TPOT 4.98 → 4.07 ms
    - c=4: +18.4% (559.80 → 662.56 tok/s), TPOT 6.45 → 5.38 ms
    - c=8: +16.4% (810.32 → 943.13 tok/s), TPOT 8.84 → 7.45 ms
    - c=16: −0.2% (past width 8, runs standard forward)
  - TP8 (512 in / 128 out, 16 prompts):
    - c=1: +17.5% (185.10 → 217.51 tok/s)
    - c=4: +12.9% (579.10 → 653.59 tok/s)
    - c=8: +15.4% (806.58 → 930.70 tok/s)

**Caveats**
- TP8 serving numbers use 512/128 and 16 prompts, not the ISL 8192 / OSL 1024 sweep used for TP4.
- The GPQA and SWE mono arms depend on a local mamba-cache fix (`mamba2_layer_cache` on `MambaPool`) that is not on the branch.
- The standard TP8 arm needed a process-local `sitecustomize` stand-in for `_allow_block_fp8_linear`; without it the standard server fails at import.
```
