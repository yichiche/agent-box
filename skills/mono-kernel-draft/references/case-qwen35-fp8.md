# Case study: Qwen3.5-397B-A17B-FP8, TP4, MI355X

[sgl-project/sgl-amd-mono#58](https://github.com/sgl-project/sgl-amd-mono/pull/58), package `sgl_amd_mono/qwen35_a17b_fp8/`. The first draft was 6.6x slower than SGLang's standard decode; the merged design is 21% faster. This file records what each version changed, the evidence that pointed to it, and what it bought, so a new model starts from the end of this path instead of its beginning.

## Contents
- Setup
- Version history
- What each version taught
- The final step
- Why Qwen3.8's monokernel gains more
- Estimates against measurements
- Process lessons

## Setup

- Model: 60 layers, 45 GDN (linear attention) and 15 full attention (every 4th), hidden 4096, MoE with 512 experts, top-10 plus a fused shared expert, Gemma RMSNorm (`1 + w`), 128x128 block-FP8 weights in aiter's (16, 16) preshuffle.
- TP4 on MI355X (gfx950), decode widths 1-8 under a full CUDA graph, aiter attention and MoE backends. Flags: `test/e2e/qwen35_a17b_fp8_server.py`.
- Benchmark: ISL 8192 / OSL 1024, random prompts, num_prompts 10c, medians.
- Constraint from the user: no import or copy of the repo's qwen38 / attnfp8 monokernels. SGLang and aiter primitives (the fused all-reduce, the MoE kernels) were allowed.

## Version history

Output tok/s and median TPOT (ms). Standard = SGLang with the same flags and no monokernel; ARF = standard with `--enable-aiter-allreduce-fusion`.

| Version | Change | c=1 tok/s (TPOT) | c=4 | c=8 | c=1 vs standard |
|---|---|---|---|---|---:|
| standard | — | 192.61 (4.98) | 559.80 (6.45) | 810.32 (8.84) | — |
| ARF | aiter fused all-reduce + norm in the baseline | 193.78 (4.94) | 574.26 (6.31) | 840.40 (8.50) | +0.6% |
| original | SGLang's ops per layer + two FlyDSL barriers per layer (grid 256) + GDN as eager torch | 29.29 (33.96) | 107.33 (36.64) | 194.74 (40.09) | −84.8% |
| g1 | barrier grid 256 → 1 | 59.44 (16.62) | 199.78 (19.39) | 335.71 (22.82) | −69.1% |
| gdn | eager GDN → two Triton kernels (conv; gated delta + gated norm) | 190.05 (5.04) | | | −1.3% |
| v3 | 120 barriers a step → 2 at step entry; residual add + norm + FP8 quant in one kernel; the gated norm writes out_proj's FP8 input | 205.70 (4.64) | | | +6.8% |
| v4 | aiter fused all-reduce + residual + Gemma norm (+ per-group FP8 quant) at every layer boundary; delta kernel loads hoisted | 207.97 (4.59) | 611.44 (5.92) | 892.47 (7.94) | +8.0% |
| v6 | in_proj_qkvz as a split-K GEMV across programs (S=8), fp32 partials summed by the conv and delta kernels | 216.87 (4.39) | 631.99 (5.67) | 912.59 (7.75) | +12.6% |
| v7 | split K inside the workgroup (`wg_dot`) for every dense projection; conv folded into the qkvz GEMV (`_proj_conv_kernel`); gate + quant kernel ahead of o_proj | 233.03 (4.07) | 662.56 (5.38) | 943.13 (7.45) | +21.0% |

v7 against ARF: +20.3%, +15.4%, +12.2% at c=1, 4, 8. c=16 (past width 8, both on the standard path): 251.17 vs 250.61 tok/s (−0.2%).

## What each version taught

**original → g1: a barrier costs what its pollers cost.** A microbenchmark of the step barrier under a CUDA graph (`scripts/barrier_bench.py`) gave 302 µs a barrier at grid 256 (every one of 131,072 threads polling the same four peers' uncached tags over xGMI) and 7.2 µs at grid 1 (thread 0 publishes, one CTA polls). At ~120 barriers a step that is 36 ms against 0.9 ms. End to end the fix saved 17.3 ms of TPOT, half the microbenchmark's projection: waits overlap with peers' work.

**g1 → gdn: eager torch was the second regression.** After the barrier fix mono was still 3.3x slower. Counting launches explained it: the GDN core as torch ops (casts, gathers, cat, exp, softplus, outer products, scatter) is ~85 kernels a layer, ~3,800 a step; at 2-4 µs each in a graph that is ~11.5 ms, the whole remaining gap. Two Triton kernels (conv + SiLU; gated delta + gated RMSNorm) matched eager to ~1e-8 relative and cut a layer from 225.7 to 10.1 µs (rows 1) and 297.4 to 11.1 µs (rows 8). TPOT fell 11.6 ms, as estimated.

**gdn → v3: two barriers a step, and quantize in the producer.** The remaining barriers (105 a step at ~4.1 µs, one per GDN layer in front of SGLang's all-reduce) protected nothing the all-reduce did not already order. Moving both phases to step entry kept the fail-stop property (a stalled rank leaves every peer timing out in a guarded wait and faulting at 0x0) at 10 µs a step. A first "inline" variant that reused one slot twice per step deadlocked: microbenchmarked sequences "01" and "0101" without compute passed, "1111" failed, because a fast rank overwrote a tag a slow rank was still polling. Rule: never write a slot twice without the other phase in between. The same version fused residual add + RMSNorm + FP8 quant and let the gated norm (one V head = one 128-wide quant group) write out_proj's FP8 input and column-major scale. Estimated 0.9 ms a step, measured 0.40 ms.

**v3 → v4: the fused all-reduce is a wash against ARF.** aiter's `custom_fused_ar_rms` and `custom_fused_ar_rms_per_group_quant` (`gemma_norm=True` takes `1 + w` in fp32, as SGLang's unfused Gemma norm; `transpose_scale=True` gives the scale layout the preshuffled GEMM reads; one-stage at ≤128 KB) replaced separate all-reduce, add, norm and quant kernels. Against the default baseline it helps; against ARF it is the same kernel, so it buys no margin there. During CUDA graph warmup the fused all-reduce returns zeros, so every downstream kernel must tolerate zero inputs. The delta kernel's load hoisting (v5 kernel) saved 1.6 µs a layer cold. The conv kernel stayed at 5.3 µs whatever its BLOCK and warps: latency-bound, only removable by fusion.

**v4 → v6: at decode widths the GEMM is serial in K.** The tuned CK block-scale GEMM took ~11.5 µs at K = 4096 for every N from 1024 to 5120 (1.7-1.8 TB/s): one workgroup walks all of K. A plain Triton GEMV was worse (14-20 µs). Splitting K 8 ways across programs, with fp32 partials that the conv and delta kernels sum and round to bf16 themselves, ran 5.6 µs (M=1) and 6.1 µs (M=8). Exactness test: bf16 values split into 8 power-of-two fp32 slices sum back exactly, so the consumer change was bit-exact before the real GEMV was swapped in. out_proj could not use this: its consumer is aiter's fused all-reduce, which wants a finished bf16 input. Estimated 0.22 ms, measured 0.20 ms.

**v6 → v7: split K inside the workgroup, fold column work into the GEMV, give row work its own kernel.** `wg_dot` splits K into 8 slices over the 4 warps of one workgroup (BN = 16 rows of the preshuffle, one batched `tl.dot` per 128-wide group scaled by activation and weight scales, fp32 sum at the end), so the GEMV returns finished values and serves every projection: qkv_proj 11.2 → 8.5 µs, out_proj 4.9 → 4.6 µs. Each qkvz workgroup owns 16 output columns, which are 16 conv channels, so the conv runs in the GEMV's epilogue: a GDN layer went from 23.6 to 16.1 µs at bs=8 (3 µs better than v6). The attention output gate first went into the GEMV ("gated GEMV") and was slower, because every N-block program redid the sigmoid, amax and quant; a separate gate + 1x128 quant kernel took 6.6 µs against 9.3 for SGLang's `fused_sigmoid_mul` + aiter quant, bit-exact. Estimated 0.2 ms at bs=8, measured 0.30 ms.

## The final step

One decode step at bs=8 on rank 0, the same 8 random 8192-token prompts on both arms (`scripts/step_table.py compare --rules scripts/rules_qwen35_fp8.py`):

| Work | Standard (kernels / µs) | Mono (kernels / µs) |
|---|---|---|
| GDN projections, conv, gated delta, gated norm, quant | 315 / 1898.5 | 90 / 770.1 |
| out_proj, qkv_proj, o_proj | 75 / 580.1 | 75 / 429.4 |
| all-reduce, residual add, Gemma norm, input quant | 301 / 1799.9 | 121 / 1098.1 |
| attention output gate and quant | 30 / 126.6 | 15 / 65.3 |
| step barriers | 0 / 0 | 2 / 10.4 |
| MoE router and experts (same kernels) | 180 / 3569.5 | 180 / 3602.1 |
| attention q/k norm, rope, KV write, paged attention (same kernels) | 75 / 769.3 | 75 / 768.3 |
| embedding, final norm, LM head, other | 7 / 115.7 | 7 / 119.1 |
| step | 983 / 8860 | 565 / 6863 |

The rows the monokernel owns went from 4.41 to 2.37 ms. The rows it leaves to SGLang are now 65% of the step, and the MoE alone is 52%.

## Why Qwen3.8's monokernel gains more

Qwen3.8's is a persistent FlyDSL kernel: one or two launches a layer with attention, the MoE and both all-reduces inside, activations kept in registers and LDS, ranks synchronized by peer-memory flags inside the kernel, and MXFP4 weights at half FP8's bytes. The first Qwen3.5 FP8 draft kept SGLang's ops and added barriers and eager torch, so it did strictly more work than the standard path. The merged #58 is a fused-launch path (8 launches a GDN layer, 13 an attention layer) whose ceiling is set by the 52% it does not own. More than ~+25% at bs=8 needs the MoE and its all-reduce inside the monokernel.

## Estimates against measurements

| Change | Estimate | Measured TPOT change |
|---|---|---|
| barrier grid 256 → 1 | −35 ms | −17.3 ms |
| eager GDN → two kernels | −11.5 ms | −11.6 ms |
| 103 barriers + two quant fusions | −0.9 ms | −0.40 ms |
| qkvz split-K across programs | −0.22 ms | −0.20 ms |
| v7 GEMV, conv fold, gate quant (bs=8) | −0.2 ms | −0.30 ms |

Removing launches and serial K loops lands near the estimate. Removing waits (barriers, syncs) delivers about half, because the wait overlaps with other ranks' work.

## Process lessons

- Benchmark both baselines before writing a kernel. The gate is +10% over standard and over ARF, at every width the spec serves.
- A profile is evidence only at the batch it claims. An older ARF profile showed a 5.3 ms forward against an 8.5 ms TPOT at c=8: it was not a bs=8 step, and its MoE and attention rows looked 3x cheaper than mono's. Profile both arms with the same seeded prompts and check the window.
- At c=8, TPOT includes prefills of arriving requests on the standard path, so it moves less than the decode kernels do. Attribute with the bs=8 profile; TTFT should not change between arms.
- Validate each kernel standalone (real shuffled weights from the checkpoint, widths 1 and 8, pad rows, a 200-step drift run for recurrent state) and time it cold with rocprofv3 before a 5-10 minute server relaunch; bundle validated kernels per relaunch.
- The SGLang build in the image had a broken small-M FP8 helper import. The fix was a stand-in installed by the spec only when the module lacks `_check`, and the same shim (`sitecustomize.py` on PYTHONPATH) for every benchmark arm, so the arms differ only by the monokernel flag. Never patch the SGLang tree.
- GSM8K at 12 threads with thinking (max_tokens 32768) took 1.5-3 hours a run; start it in the background. The standard path scored 0.945 (7 of 200 truncated at the token limit) and mono 0.97: report both.
- Two specs that register the same architecture conflict (#57 registers `Qwen3_5MoeForConditionalGeneration` too). The second to merge needs a dispatching spec, as `minimax/spec.py` does for MiniMax-M3 and M3.1.
- Merging main into a pushed branch puts other authors' commits in the push range, and the identity pre-push hook blocks it. Push the merge to a new branch instead of force-pushing.
