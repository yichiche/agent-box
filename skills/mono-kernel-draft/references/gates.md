# Gates, benchmark protocol and PR evidence

The tests mirror `test/e2e/test_qwen35_a17b_fp8_server.py` and `test/unit/test_qwen35_a17b_fp8_spec.py`. Copy their shape for a new model.

## Contents
- Server module
- Tests to write
- Benchmark protocol
- Profile protocol
- PR evidence

## Server module

`test/e2e/<model>_server.py` defines:

- `MODEL`: the checkpoint path, overridable by an env var.
- `ENV`: `SGLANG_USE_AITER=1`, `AITER_ONLINE_TUNE=0`, plus the model's needs.
- `ARGS`, which includes:
  - TP and the attention and MoE backends.
  - `--cuda-graph-config` with decode `bs` equal to the spec's widths.
  - `--max-running-requests` above the widest width.
  - `--disable-radix-cache`.
  - The reasoning parser if the model thinks.

The gates and `scripts/bench_server.py` both read this module, so benchmarks serve the flags that were validated.

## Tests to write

| Test | How | Pass |
|---|---|---|
| Unit (CPU) | `pytest test/unit`. One test per reason in `config_disable_reasons` and `model_disable_reasons` (wrong shape, dtype, bias, scale layout, norm type, TP, backend). `test_contract.py` pins every `SGLANG_READS` name. | all pass |
| Kernel numerics (GPU, standalone) | Each new kernel against the SGLang op it replaces: real checkpoint weights in SGLang's loaded layout, widths 1 and 8, pad rows, and 200 steps for recurrent state. | bit-exact where the math allows, else within the spec's `Numerics` |
| Check mode | Server with `SGLANG_AMD_MONO_CHECK=1` and graphs off. Pass `--cuda-graph-config '{"decode":{"backend":"disabled"},"prefill":{"backend":"disabled"}}'`, because the JSON in ARGS wins over per-phase flags. Generate at widths 1, 3 and 8. | every launch kind logged at every width; no `monokernel check violation` |
| KL | `sglang.test.kl_test_utils.test_input_output_logprobs_match_helper` at widths 2, 3, 7, 8, 512 new tokens, `/flush_cache` before each. | `kl_div` under 0.06 (calibrate with `/kl-consistency-test`) |
| GSM8K | `run_sgl_eval` gsm8k: 200 examples, 12 threads (past the widest width, so standard and mono steps mix), max_tokens 32768, temperature 1.0, top_p 0.95, seed 42, thinking on for reasoning models. | > 0.90 |
| Fault injection | `SGLANG_AMD_MONO_FAULT_INJECT=<rank>:<site>[:<after>]`, e.g. `1:1:100` (rank 1 stalls at wait site 1 after 100 launches), then two long greedy requests. | no text reaches the client, the server exits, every fault is at 0x0 |
| Lint | `pre-commit run --all-files` | exit 0 |

Notes:

- **GSM8K runtime.** At 12 threads with thinking, a 397B model takes 1.5-3 hours: steps past the widest width run without graphs. Start it in the background early.
- **GSM8K on both arms.** Run the standard path with identical eval settings and report both scores and their truncations. At temperature 1.0 they differ by a few points either way; #58 measured 0.945 standard and 0.97 mono.
- **Check-mode reference.** The reference call advances recurrent state. Save the touched slots, run SGLang's layer, record its outputs, restore the slots, then run the monokernel (see `run_k1` in `qwen35_a17b_fp8/gfx950/forward.py`).
- **Server hygiene.**
  - Before each launch, confirm the GPUs are free with `/gpu-status`; the e2e helper refuses busy GPUs.
  - Stop only the servers you started, with `sglang.srt.utils.common.kill_process_tree(pid)`.

## Benchmark protocol

- **Arms.** Three, identical except one flag (`scripts/bench_server.py`):
  - standard;
  - arf, the standard arm plus `--enable-aiter-allreduce-fusion`;
  - mono, the standard arm plus the monokernel flag.

  Every arm gets the same env workarounds.
- **Workload.** ISL 8192 / OSL 1024, at c = 1, 4 and 8 inside the widths and c = 16 past them. num_prompts = 10c, random prompts with range ratio 1, 2 warmup requests, seed 1 (`scripts/bench_client.sh`). Add IL1024 / OL1024 when asked, but claim on 8192 / 1024.
- **Gate.** Mono gains at least 10% output throughput over both other arms at c = 1, 4 and 8, and stays within ±2% at c = 16. `scripts/bench_table.py` prints the verdict and exits non-zero on a failure.
- **c = 16.** It runs past the captured graph sizes on both arms (#58: TPOT ~62 ms, 251 tok/s), so it tests the fallback, not speed.
- **Reading the numbers.**
  - Report medians.
  - TTFT must not move, because prefill runs SGLang's path; if it moves, the arms differ in more than the flag.
  - At c = 8, TPOT includes prefills of arriving requests, so attribute gains with the profile.

## Profile protocol

1. **Capture.** On each arm, run `scripts/prof_decode.py --rows 8 --tag <arm>`. The prompts are seeded and identical across arms.
2. **Compare.** On the rank-0 traces, run:

   ```bash
   scripts/step_table.py compare "<std>/*TP-0-DECODE*" "<mono>/*TP-0-DECODE*" \
     --rules <model rules file> --outside <barrier kernel regex> \
     --expect <once-a-layer kernel regex>=<layer count>
   ```

   Start the rules file from `scripts/rules_qwen35_fp8.py`.
3. **Validate.** The window must be one step: every `--expect` count matches. The forward plus ~0.4 ms must be close to the median TPOT at c = 8. Otherwise recapture.

## PR evidence

The sgl-amd-mono PR body holds the following; draft it with `/commit-push-pr`:

1. **e2e table**: concurrency, standard tok/s, mono tok/s, change, TPOT standard → mono, TTFT, and the same against ARF.
2. **Kernel table** from `step_table.py compare`: work row, standard (kernels / µs), mono (kernels / µs), and the step total.
3. **Accuracy**: GSM8K for both arms with truncations, KL per width, check-mode worst metrics, fault-injection result, unit-test count.
4. **Environment**: image, ROCm, torch, Triton, FlyDSL, and the SGLang and aiter commits.
5. **Not covered**: other TP sizes and GPUs, widths, speculative decoding, and the design's limits. For example: "not one persistent launch a layer: a GDN layer is 8 launches; the MoE is 52% of the step and is the follow-up". Also any same-architecture conflict with another open PR.
