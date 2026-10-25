---
name: mono-kernel-draft
description: Draft an SGLang AMD monokernel (a new sgl-amd-mono spec, forward and kernels) for a named model, or speed up an existing monokernel PR or branch, using the measured playbook that took Qwen3.5-397B-A17B-FP8 TP4 decode on MI355X from 6.6x slower than SGLang to 21% faster. Covers launch-count budgeting, step barriers, fused all-reduce/norm/quant boundaries, split-K GEMV, epilogue fusion, numerics, the four e2e gates and an accuracy-gated three-arm benchmark. Use when the user says '/mono-kernel-draft', names a model to write a mono-kernel or monokernel for, or asks why a monokernel is slower than the standard path or how to make one faster.
category: kernel-opt
---

# Monokernel drafting and optimization

A monokernel is worth merging only if it beats SGLang's best standard path by at least 10% at every decode width it serves, and passes the gates. The first Qwen3.5 FP8 draft wrapped SGLang's ops with barriers and eager torch and ran 6.6x slower. The same model reached +21% by cutting launches, never by adding sync. Read [references/playbook.md](references/playbook.md) before designing anything.

## Modes

| Invocation | Mode | Starts at |
|---|---|---|
| `/mono-kernel-draft <model> [tp=N] [gpu=gfx950]` | Draft a new spec | Step 1 |
| `/mono-kernel-draft <PR URL or branch>` | Optimize an existing monokernel | Step 2, on the PR's head |
| "why is the monokernel slower?" | Diagnose | Step 2, then the smell table in the playbook |

## Contract: settle before writing code

Ask with AskQuestion when any of these is unclear:

- **Model and checkpoint.** The HF name, the local path, and the dtype (block FP8, MXFP4, bf16).
- **Hardware and widths.** TP size, ISA (gfx950 = MI355X), and decode widths (default 1-8).
- **Gate.** At least +10% output throughput over the standard arm and over the ARF arm (`--enable-aiter-allreduce-fusion`) at c = 1, 4 and 8, ISL 8192 / OSL 1024. Parity (±2%) at c = 16.
- **Reuse policy.** May the draft import or copy other monokernels in the repo? SGLang and aiter primitives are allowed unless the user says otherwise.
- **Ambition.**
  - A fused-launch path takes days and owns norms, quants, projections and state ops.
  - A persistent kernel takes weeks and owns attention, the MoE and the all-reduces.
  - Measure in Step 2 before choosing.

## Safety

- **Run inside the container.** Work in the sgl-amd-mono checkout there, typically `/sgl-workspace/sgl-amd-mono`, on a new branch from `origin/main`.
- **Never edit SGLang or aiter.**
  - Model-specific fixes live in the spec.
  - Environment workarounds go into every benchmark arm.
- **GPUs.** Run `/gpu-status` before every launch. Never kill a process you did not start. Stop your own servers with `sglang.srt.utils.common.kill_process_tree(pid)`.
- **Commit and push.** Commit only after the gates pass, then `/commit-push-pr`. No `--no-verify`, no force-push, and confirm before every push.

## Workflow

Copy this checklist and keep it updated:

```
- [ ] 1 Inventory: model, layers, shapes, dtypes, SGLang ops per layer
- [ ] 2 Measure: standard + ARF bench, bs=8 profile, kernel table
- [ ] 3 Budget and design: owned vs kept rows, launches per layer, estimate
- [ ] 4 Skeleton: spec, refusals, unit tests, fallback forward
- [ ] 5 Kernels: one at a time, standalone exactness + cold timing
- [ ] 6 Serve and iterate: check mode, bench, profile, next target
- [ ] 7 Gates: check mode, KL, GSM8K, fault injection, lint
- [ ] 8 Deliver: PR evidence tables, /commit-push-pr
```

### Step 1: Inventory

- **Read the model.** Read SGLang's model file (`python/sglang/srt/models/<arch>.py`) and the checkpoint's `config.json`. Record:
  - layer kinds and their counts;
  - hidden size and head counts per rank;
  - norm type (Gemma `1 + w` or plain);
  - quant format and weight layout after loading (`process_weights_after_loading`);
  - the MoE (experts, top-k, shared expert) and the decode backends.
- **Read the reference spec.** The closest spec in the repo is the template for MonoSpec, `SGLANG_READS` and the README rows. Read its `spec.py`, `gfx950/forward.py` and its tests, and `qwen35_a17b_fp8/` for a fused-launch path.
- **Copy nothing without permission.** Do not import or copy another spec's kernels unless the reuse policy allows it.

### Step 2: Measure before designing

Run the scripts inside the container. `/home/yichiche` is mounted there, so they live at `S=/home/yichiche/agent-box/skills/mono-kernel-draft/scripts`. Each has `--help`.

1. **Server module.** Write `test/e2e/<model>_server.py` with MODEL, ENV and ARGS (see [references/gates.md](references/gates.md)), or reuse the PR's.
2. **Benchmark the baselines.** Benchmark the standard arm, then the ARF arm. Keep each server alive only for its own bench:
   ```bash
   python3 $S/bench_server.py --repo $REPO --server-module <model>_server --arm standard \
     --gpus 4,5,6,7 > /tmp/standard.log 2>&1 &
   pid=$!; until curl -sf localhost:25000/health_generate >/dev/null; do sleep 15; done
   TOKENIZER=<ckpt> OUT=/tmp/mono-bench bash $S/bench_client.sh standard
   python3 $S/prof_decode.py --rows 8 --tag standard    # only for standard and mono
   python3 -c "from sglang.srt.utils.common import kill_process_tree as k; k($pid)"
   ```
   `prof_decode.py` captures a bs=8 decode step on that arm.
3. **Build the kernel table.** Run `python3 $S/step_table.py summary "<trace TP-0>" --expect <once-a-layer kernel>=<layers>`. Start a `--rules` file from `$S/rules_qwen35_fp8.py`.

In Optimize mode:

1. **Check out the PR head** in the container repo: `git fetch origin pull/<n>/head:pr-<n> && git checkout pr-<n>`. Use the PR's server module.
2. **Measure the mono arm too.** Run steps 2 and 3 for the PR's mono arm (`--arm mono`).
3. **Compare.** Run `step_table.py compare STD MONO --rules ... --outside <barrier regex>`. That table is the to-do list: the row with the biggest gap is the next target.

### Step 3: Budget and design

- **Owned and kept.** Classify every row as owned (the monokernel replaces it) or kept (stays on SGLang). Upper bound ≈ owned rows × (1 − new/old).
- **Count launches.** Write the per-layer launch plan with a target count for each layer type. Each launch still costs ~2-4 µs, so the step must launch well under the standard's count.
- **Apply the rules in payoff order** (playbook):
  1. no eager torch;
  2. two barriers a step;
  3. one fused all-reduce/norm/quant call at each boundary;
  4. producers write the next GEMM's FP8 input;
  5. split-K for small-M GEMV;
  6. column work into GEMV epilogues and row work into its own kernel;
  7. no merges across workgroups;
  8. round where SGLang rounds.
- **Estimate.** Estimate µs per change. Launch and serial-K removals land near the estimate. Removing a wait delivers about half.
- **Re-scope if needed.** If the estimate cannot clear +10% at c=8, say so now and re-scope. Usually that means owning the MoE.

### Step 4: Skeleton

The package `sgl_amd_mono/<model>/` holds:

- `spec.py`, with:
  - `MonoSpec`, its devices, widths and TP sizes;
  - `Requirements`: dtypes, attention backends and server args;
  - `Numerics` tolerances;
  - `config_disable_reasons` and `model_disable_reasons`, one reason per unsupported shape, dtype or layout;
  - `_build` and `forward`.
- `check.py`, `gfx950/forward.py`, `gfx950/barrier.py` and the kernel modules.

Around the package:

- **Registration.** Register the spec in `SPECS`. Two specs for one architecture need a dispatching spec (see `minimax/spec.py`).
- **SGLANG_READS.** List every SGLang attribute the forward reads in `SGLANG_READS`; `test/unit/test_contract.py` pins them.
- **Forward.**
  - Route by the CUDA graph key.
  - Fall back to `type(lm).forward` for embeddings, PP, multimodal inputs and rows past the widest width.
  - Make the first forward SGLang's own ops, so check mode passes before you optimize.
- **Unit tests.** Write one CPU test per refusal.
- **Docs.** Add the README rows (Supported Models, Usage, Repository Structure, Testing selectors, and the catch-all `not ...` selector), plus a CODEOWNERS line.

### Step 5: Kernels, one at a time

For each fused kernel, in order of the budget's payoff:

1. **Write a standalone test** against SGLang's op. Use real checkpoint weights in the loaded layout, widths 1 and 8 with pad rows, and 200 steps for recurrent state. Aim for bit-exact, or within an ulp.
2. **Time it cold** with rocprofv3. Hot loops understate decode's cold-weight cost.
3. **Keep it only if it wins.** Record it with its numbers. A losing variant goes in the PR notes as rejected, with its numbers.

Bundle the validated kernels and relaunch the server once per bundle; a 397B relaunch costs 5-10 minutes.

### Step 6: Serve and iterate

- **Every bundle.** Run check mode at widths 1, 3 and 8, then benchmark the mono arm at c=1, 4 and 8.
- **When the gain stalls.** Profile mono with `prof_decode.py` and rerun `step_table.py compare`.
- **Verdict.** Run `python3 $S/bench_table.py --dir /tmp/mono-bench --arms standard,arf,mono` after each version. Track every version's tok/s in a table, as in [references/case-qwen35-fp8.md](references/case-qwen35-fp8.md).
- **Stopping.** Stop at the gate plus margin. If you stop short of it, report what blocks it and the next target. Never present a gain that only holds against the weaker baseline.

### Step 7: Gates

Implement and run the tests in [references/gates.md](references/gates.md): check mode, KL, GSM8K on both arms, fault injection, unit tests and `pre-commit run --all-files`. GSM8K takes 1.5-3 hours, so start it in the background while you draft the PR.

### Step 8: Deliver

Draft the PR with `/commit-push-pr`. The body holds the e2e table against both baselines, the `step_table.py compare` kernel table, accuracy for both arms, the environment, and a "not covered" list, including any same-architecture conflict with an open PR.

## Scripts

| Script | Use |
|---|---|
| `bench_server.py` | Serve one arm (standard, arf, mono) from the repo's e2e server module; refuses GPUs that already serve; `--dry-run` |
| `bench_client.sh` | ISL 8192 / OSL 1024 sweep, num_prompts = 10c, one JSON per concurrency |
| `bench_table.py` | Median tok/s, TPOT and TTFT table, deltas, gate and parity verdict; exits 1 on FAIL |
| `prof_decode.py` | Seeded identical decode batch on each arm, `/start_profile` decode traces per rank |
| `step_table.py` | One-step kernel table (`summary`) or standard-against-mono comparison (`compare`), with window and `--expect` count checks |
| `rules_qwen35_fp8.py` | Example `--rules` file: row labels plus context-dependent `classify` |
| `barrier_bench.py` | µs per barrier phase under graph replay, per grid; proves a phase sequence completes |

## References

- [references/playbook.md](references/playbook.md): the budget, rules 1-12, a smell table, gfx950 notes, reference numbers, rejected designs and open targets.
- [references/case-qwen35-fp8.md](references/case-qwen35-fp8.md): the version history from 29 to 233 tok/s, the evidence behind each step, estimates against measurements, and process lessons.
- [references/gates.md](references/gates.md): the tests and their thresholds, the benchmark and profile protocols, and the PR evidence.
