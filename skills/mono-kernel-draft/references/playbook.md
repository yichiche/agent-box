# Monokernel design playbook

Rules distilled from sgl-amd-mono#58 (Qwen3.5-397B-A17B-FP8, TP4, MI355X) and the repo's persistent monokernels. The numbers are MI355X measurements: use them to calibrate an estimate, then measure your own. The history behind each rule is in [case-qwen35-fp8.md](case-qwen35-fp8.md).

## Contents
- Ambition and budget
- Rules, in payoff order
- Smells: symptom, cause, fix
- gfx950 kernel notes
- Reference numbers
- Rejected designs
- Open targets after #58

## Ambition and budget

| | Fused-launch decode path | Persistent monokernel |
|---|---|---|
| Launches a layer | several (#58: 8 a GDN layer, 13 an attention layer) | one or two (K1, K2), plus a tail launch |
| Owns | norms, quants, dense projections, conv and recurrent state; SGLang keeps the attention core and the MoE | attention, MoE and both all-reduces |
| Sync | aiter custom all-reduce, plus two guarded barriers at step entry | guarded peer-memory waits inside the kernel |
| Seen | +16-21% at c=1-8 (#58) | larger (Qwen3.8, which also has MXFP4's half-size weights) |

Budget from the standard step's bs=8 profile on rank 0:

- **Owned**: the µs of the rows the monokernel will replace. **Kept**: everything that stays on SGLang (usually the MoE and the attention core).
- A fused-launch path cut #58's owned rows by 46% (4.41 → 2.37 ms of an 8.86 ms step). TPOT at c=8 fell 1.39 ms and throughput rose 16.4%.
- When kept rows exceed half the step, a fused-launch path tops out near +25%. Say so before Step 4 and offer the persistent design, or plan the MoE as the follow-up.

## Rules, in payoff order

**1. Count launches first.** Every kernel in a CUDA graph still costs ~2-4 µs: launch, drain and a cold HBM round trip. The monokernel's step must launch far fewer kernels than the standard step (#58: 983 → 565 at bs=8). A draft whose count is not well below the standard's cannot win.

**2. No eager torch in the decode forward.** Every cast, `index_select`, `cat`, `exp`, `clamp` or scatter is a kernel. Fuse each sequence up to its next data-dependence boundary into one Triton or FlyDSL kernel. #58's GDN core went from ~85 kernels and 225.7 µs a layer to two kernels and 10.1 µs (rows 1).

**3. Barriers: two a step, one CTA, at step entry.**
- The pollers set the cost. 256 CTAs polling uncached peer tags take 300-344 µs a barrier; one CTA with thread 0 publishing takes 4-9 µs.
- A barrier in front of SGLang's all-reduce buys nothing, because the all-reduce already orders the ranks. #58's 120 per-layer barriers cost 17 ms of TPOT.
- Keep what the fail-stop contract needs: phase 0 and phase 1 at step entry, 10 µs a step. A stalled rank then stops every rank inside a guarded wait, with a fault at 0x0, instead of hanging in RCCL. The fault-injection gate checks this.
- Never write a phase's slot twice without the other phase in between. A fast rank would overwrite the tag a slow rank still polls, and the slow rank deadlocks until its deadline. Prove the sequence with `scripts/barrier_bench.py --phases`.

**4. One aiter call at each layer boundary.** The all-reduce, residual add, norm and FP8 quant are one call:

```python
comm = get_tp_group().ca_comm  # None or .disabled -> all-reduce + separate norm
y, res = comm.custom_fused_ar_rms(partial, res, norm.weight, norm.variance_epsilon,
                                  one_stage, gemma_norm=True)
q, res, scale, y = comm.custom_fused_ar_rms_per_group_quant(
    partial, res, norm.weight, norm.variance_epsilon, 128, one_stage,
    emit_bf16=True, transpose_scale=True, gemma_norm=True)
```

- `gemma_norm=True` takes `1 + w` in fp32, as SGLang's unfused Gemma norm does. A precomputed bf16 `1 + w` would round it, up to ~0.2% a layer.
- `one_stage` applies to payloads of at most 128 KB.
- Keep the MoE's `reduce_results=False`, so the next layer's input norm reduces the partial.
- Graph warmup returns zeros, so downstream kernels must accept zero inputs.
- This gains nothing against the ARF baseline, which runs the same kernels. Beat ARF elsewhere.

**5. The producer writes the next GEMM's FP8 input.** When a 1x128 quant group lines up with a producer's tile, quantize in that producer's epilogue. Write the column-major scale the preshuffled GEMM reads. In #58, one V head is one quant group of out_proj's input, so the gated norm writes it.

**6. Small-M GEMV: split K.**
- At M ≤ 8 the block-scale CK GEMM walks all of K in one workgroup. At K = 4096 it takes ~11.5 µs for every N from 1024 to 5120: it is bound by latency, not bandwidth.
- Default: split K inside the workgroup (`wg_dot` in `qwen35_a17b_fp8/gfx950/gemv.py`). S = 8 slices over 4 warps, BN = 16 rows of the (16, 16) preshuffle, one batched `tl.dot` per 128-wide group times its activation and weight scales, and an fp32 sum at the end. `tl.dot` needs at least 16 rows, so mask M up to 16. qkv_proj went 11.2 → 8.5 µs.
- Split across programs, writing fp32 partials, only when your own consumer sums the partials (11.5 → 5.6 µs). It is impossible when the consumer is an external kernel that wants bf16, such as the fused all-reduce. Never sum partials with atomics (see gfx950 notes).
- An unsplit Triton GEMV is slower than CK (14-20 µs).

**7. Column work goes into the GEMV epilogue; row work gets its own kernel.**
- Each GEMV workgroup owns BN output columns. Work that is independent per column fits its epilogue: a depthwise conv over projection channels, a passthrough store. #58's `_proj_conv_kernel` brought a GDN layer from 23.6 to 16.1 µs.
- Work over a whole row (sigmoid gate, amax, quant) inside a GEMV is redone by every N-block program, so the gated GEMV was slower. Run it as one small kernel ahead of the GEMV: gate + quant took 6.6 µs against 9.3 µs, bit-exact.

**8. Do not merge across a cross-workgroup dependency.** Two launches (~2 µs each in a graph) beat one kernel with an arrival counter. On gfx950 an agent-scope release/acquire writes back and invalidates L2. The merged GDN kernel ran 18.4 µs against 10.5 µs for its two parts.

**9. Remove latency-bound kernels; do not tune them.** A kernel whose time stays flat across BLOCK and num_warps (#58's conv, 5.3 µs) is paying launch cost and dependent HBM round trips. Fold it into a neighbour.

**10. Round where SGLang rounds.**
- Projection outputs go to bf16 before the conv. Beta goes through the projection dtype. The core goes to bf16 before the gated norm.
- Quant scale is amax/448, with aiter's epsilon floor and its bf16 pre-rounding.
- Then check mode is bit-exact or within an ulp, and KL stays far under its bound (#58 worst 0.0123 against 0.06).

**11. Read weights in place.**
- In aiter's (16, 16) preshuffle, element (n, k) of [N, K] sits at [n // 16, k // 32, k // 16 % 2, n % 16, k % 16] of [N/16, K/32, 2, 16, 16]. Block scales are fp32 [N/128, K/128].
- Copy a weight only when a kernel needs another layout or precision. Copy it once at build time and log the copy.

**12. Route by the graph key; fall back for everything else.**
- Every rank must make the same decision, and a captured graph replays the decision made at capture.
- Fall back to `type(lm).forward` for embeddings, pipeline parallelism, multimodal inputs and rows past the widest width.
- Steps wider than the widest width run SGLang's path, so the c=16 benchmark must land at parity.

## Smells: symptom, cause, fix

| Symptom | Likely cause | Fix |
|---|---|---|
| Mono step launches as many kernels as the standard step | wrapping SGLang ops, not fusing | rules 1, 2 |
| Barrier kernel over 10 µs, or more than two a step | grid > 1 polling, per-layer barriers | rule 3 |
| Dozens of sub-5 µs kernels a layer from the monokernel's own module | eager torch | rule 2 |
| All-reduce followed by add, norm or quant kernels | unfused boundary | rule 4 |
| A quant kernel right after a producer you own | quant not in the epilogue | rule 5 |
| GEMV time flat across N | serial K loop | rule 6 |
| Kernel time flat across BLOCK and warps | latency-bound | rule 9 |
| Merged kernel slower than its parts | agent-scope atomics, replicated gathers, spills | rule 8, gfx950 notes |
| Gain shrinks with concurrency | the MoE and attention grow with batch and stay on SGLang; prefills inflate c=8 TPOT | budget; kernel table; TTFT |
| SGLang-owned rows cost more in the mono trace than in the standard trace | the two profiles ran different batches or contexts | recapture both with `prof_decode.py` |
| KL high at some widths only | width-dependent reduction order, pad rows leaking into state | `/kl-consistency-test` |
| Fault test: a fault other than 0x0, or the server keeps running | a wait without a deadline, or a barrier placed after the first collective | guarded waits, step-entry barriers |

## gfx950 kernel notes

- **L2 coherence.** L2 is per XCD and not coherent across XCDs. An agent-scope release is `buffer_wbl2 sc1` plus `s_waitcnt vmcnt(0)`, and an acquire is `buffer_inv sc1`: microseconds each. Kernel boundaries pay this once. Avoid handoffs between workgroups inside a kernel, and atomics for split-K sums.
- **Triton layouts.** Shape tiles so the blocked layout covers the threads one to one. A [4, 128] tile over 512 threads avoids a 16x replicated gather. Replication saturated address generation: the merged kernel without atomics still ran 17.4 µs against 12.5 µs.
- **Load scheduling.** The AMDGPU scheduler sinks loads next to their uses to save VGPRs, and reordering the source does not change it. Read the ISA (`s_waitcnt`, scratch use) before guessing.
- **`tl.debug_barrier()`** waits on `vmcnt(0)` and `lgkmcnt(0)`.
- **Cold timing.** Hot-loop timing understates the cold cost decode sees (delta kernel: 10.12 against 10.40 µs hot, 7.18 against 8.79 µs cold). Time with rocprofv3 on cold weights.
- **FP8.** e4m3fn converts with hardware RNE; FP8_MAX is 448.

## Reference numbers (MI355X, TP4, #58)

| Item | Value |
|---|---|
| A tiny kernel inside a CUDA graph | ~2-4 µs |
| Step barrier, 1 CTA / 256 CTAs | 4-9 µs / 300-344 µs |
| Block-scale CK GEMM, M ≤ 8, K = 4096 | ~11.5 µs, flat in N |
| Split-K GEMV across programs, S = 8, K = 4096 | 5.6 µs (M = 1), 6.1 µs (M = 8) |
| In-workgroup split-K GEMV: qkv_proj, out_proj | 8.5 µs (CK 11.2), 4.6 µs (CK 4.9) |
| aiter fused all-reduce + Gemma norm (+ quant), bs = 8 | 8-10 µs a call, 120 a step |
| GDN layer: eager torch, two kernels (rows 1 / 8) | 225.7 / 297.4 µs, 10.1 / 11.1 µs |
| GDN layer at bs = 8: CK path, #58 final | 23.6 µs, 16.1 µs |
| Sigmoid gate + 1x128 quant: two kernels, one | 9.3 µs, 6.6 µs |
| Sampling and bookkeeping outside the graph | ~0.4 ms a step |

## Rejected designs (#58)

- Conv and gated delta merged into one kernel with an arrival counter: 18.4 against 10.5 µs (rows 1), 29.5 against 11.4 µs (rows 8).
- The same merge without atomics: 17.4 against 12.5 µs (replicated gathers).
- Gated GEMV, with the sigmoid gate and quant in every N-block program: slower than gate_quant plus the GEMV.
- An unsplit Triton GEMV: 14-20 µs against CK's 11.5 µs.
- Cross-program split K for out_proj: the fused all-reduce wants bf16, and nothing sums the partials.
- Conv BLOCK and num_warps sweeps: flat at 5.3 µs.
- Source-level load reordering: no change.
- ARF on the baseline as the monokernel's win: +0.6% at c=1 and +2.6-3.7% at c=4/8. A flag the baseline can flip does not count.

## Open targets after #58 (bs = 8, rank 0, 6.86 ms step)

- **MoE**, 3.60 ms (52%): `smallm_f8_p1` 1.97 ms, `p2` 1.02 ms, router 0.61 ms, 60 each. Next: own the MoE and its all-reduce in a persistent kernel (see `/optimize-moe-kernel`).
- **Fused all-reduce calls**, 120 at ~1.1 ms: fewer only in a persistent design.
- **Attention prep**: q/k norm, mRoPE and the KV write at ~4.4 µs each a layer.
- **Delta kernel**: 8.5 µs at bs=8 against 6.6 µs at bs=1. Splitting V across programs is blocked because the gated norm needs the whole V row.
- **Router**: 7-10 µs a layer (513 blocks plus atomic tickets for the top-k).
