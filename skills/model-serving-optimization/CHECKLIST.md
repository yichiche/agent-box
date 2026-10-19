# AMD Kernel Optimization Checklist

Copy this into the experiment log. Mark `N/A` only with a reason.

## Baseline and trace

- [ ] Pin model/checkpoint, quantization, source/dependency/image revisions.
- [ ] Record GPU architecture, clocks/power mode, count, and topology.
- [ ] Record TP/EP/PP/DP, per-rank dimensions, server and benchmark commands.
- [ ] Save raw logs, benchmark results, traces, and source hashes.
- [ ] Verify baseline correctness, accuracy, and benchmark parsing.
- [ ] Confirm capture is after warmup and inside the measurement window.
- [ ] Quantify profiler overhead; do not quote profiled-run throughput.
- [ ] Determine whether graph replay hides child kernels.
- [ ] Separate execution phases and CPU/synchronization where possible.
- [ ] Recover actual shape distributions; concurrency is not kernel `M`.
- [ ] Capture low, median, and tail ranks/requests.

## Kernel ledger and roofline

- [ ] List every kernel above the materiality threshold.
- [ ] Record calls, total time, p50/p90, phase, stream, rank, and overlap.
- [ ] Locate source, call site, selector, backend, and fallback.
- [ ] Record shape, stride, layout, dtype, accumulator, padding, and topology.
- [ ] Estimate useful FLOPs and compulsory bytes.
- [ ] Measure practical HBM bandwidth and minimal launch cost.
- [ ] Use the actual dtype/instruction peak, not marketing peak.
- [ ] Include unpack, scales, casts, reductions, atomics, and epilogues.
- [ ] Record registers, LDS, occupancy, waves, and spills where relevant.
- [ ] Separate useful work from padding, idle experts, and workgroups.
- [ ] Include link limits and slowest-rank makespan for collectives.
- [ ] Calculate attainable time, confidence, efficiency, and recoverable time.
- [ ] Rank work by recoverable end-to-end time.

## Existing implementation search

- [ ] Inspect SGLang dispatch predicates and selectors.
- [ ] Inspect AITER registry, generated configs, CK, Triton, HIP, and ASM.
- [ ] Verify candidate architecture, dtype, layout, shape, and graph support.
- [ ] Benchmark candidates at exact production and neighboring shapes.
- [ ] Prefer a selector/config fix when it closes the gap.
- [ ] Preserve the prior path outside the measured winning region.

## Optimization patterns

- [ ] Remove work before rewriting a kernel.
- [ ] Cache invariant metadata, indices, scales, weights, or quantized inputs.
- [ ] Eliminate repeated host/device synchronization.
- [ ] Fuse launch-bound adjacent operations.
- [ ] Measure gather/repack cost against the faster kernel it unlocks.
- [ ] Parallelize work proportional to context, pages, tokens, or experts.
- [ ] Add small-M specialization only below a measured crossover.
- [ ] Tune structurally different stages independently.
- [ ] Reduce padded grids and idle workgroups.
- [ ] Check vectorization, coalescing, cache policy, LDS, and bank conflicts.
- [ ] Balance occupancy against VGPR/SGPR, LDS, pipeline depth, and spills.
- [ ] Overlap work only after proving stream and lifetime safety.

## Attention and KV

- [ ] Separate prefill, context prefill, decode, verify, and draft-extend.
- [ ] Record head dimension, GQA, q_len, KV dtype/layout, and page size.
- [ ] Compare paged and contiguous paths to isolate layout versus kernel cost.
- [ ] Include Q/KV conversion and quantization launch costs.
- [ ] Compare long-context achieved bandwidth with the streaming ceiling.
- [ ] Parallelize context-linear KV/page/index work.
- [ ] Allocate split-KV work from actual sequence lengths for skewed batches.
- [ ] Reuse gather/planning metadata across layers when invariant.
- [ ] CPU-check shuffled page tables, page sizes, partial pages, and
  prefix-plus-extend indexing.

## MoE, GDN, and speculative paths

- [ ] Time MoE routing, alignment, gate/up, activation, down, and combine.
- [ ] Record actual and padded routed rows per expert/rank.
- [ ] Test captured and adversarial route distributions; report slowest rank.
- [ ] Tune gate/up and down independently.
- [ ] Check low-precision unpack and scale overhead.
- [ ] Separate small-M from medium/large-M kernels.
- [ ] Separate GDN projections, recurrent update, normalization, and state move.
- [ ] Test packed projections sharing one input quantization.
- [ ] Guard packed/fused paths by actual rows, not concurrency.
- [ ] Time target verify, each draft step, draft-extend, metadata, and acceptance.
- [ ] Record real acceptance and checkpoint quantization exclusions.
- [ ] Test lower-precision draft weights against speed, memory, and acceptance.
- [ ] Validate eager fallback above graph limits.

## Cache and AgentX

- [ ] Record per-turn context/output, live batch, q_len, and length skew.
- [ ] Record KV/recurrent-state hit, eviction, capacity, and transfer volume.
- [ ] Tune KV and recurrent-state host capacity independently when justified.
- [ ] Label real versus simulated MTP acceptance.
- [ ] Measure whether prefill chunks block decode.
- [ ] Compare matched session/turn IDs if completion sets differ.
- [ ] Use unprofiled matched replay for final numbers.

## Implementation choice

- [ ] Retune selector/config before rewriting.
- [ ] Use Triton for iteration and portability.
- [ ] Use HIP/C++ for lower-level instruction, memory, and launch control.
- [ ] Use ASM only for a persistent, material architecture-specific roofline gap.
- [ ] For gfx950 ASM, follow
  [`gfx950-asm-development`](../gfx950-asm-development/SKILL.md).
- [ ] Define exact guards and crossover.
- [ ] Add a kill switch for risky specialized paths.
- [ ] Fall back safely on build/load/runtime incompatibility.

## Correctness and performance gates

- [ ] Compare with an independent operator reference.
- [ ] Test zero, one, tail, ragged, boundary, and neighboring shapes.
- [ ] Test supported dtype/layout/topology/scale combinations.
- [ ] Test eager, graph replay, dispatch, fallback, and kill switch.
- [ ] Run model accuracy with enough output budget.
- [ ] Check MTP acceptance after draft/verify changes.
- [ ] Use rotating inputs or cache flushing when residency biases timing.
- [ ] Repeat fresh-process measurements.
- [ ] Confirm intended selector/kernel in the after trace.
- [ ] Confirm predicted counter/timing movement.
- [ ] Run matched fixed and AgentX A/B as applicable.
- [ ] Report TPOT/TTFT/E2E/interactivity p50/p90, throughput per accelerator,
  failures, completions, cache hits, and acceptance.
- [ ] Re-profile and update the ledger after every accepted change.

## Done

- [ ] Every material kernel is optimized, removed, below noise, or blocked with
  a documented reason.
- [ ] Remaining roofline gaps and confidence are explicit.
- [ ] Negative experiments are recorded.
- [ ] Broad and workload-specific wins are labeled.
- [ ] Final report gives current/attainable/after time and recovered GPU time.
- [ ] The next bottleneck is identified.
