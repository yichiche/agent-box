---
name: model-serving-optimization
description: Consume AMD GPU traces and drive end-to-end kernel optimization toward measured hardware rooflines across SGLang, AITER, Triton, HIP, and assembly. Use when finding all material kernel bottlenecks, selecting faster existing AITER implementations, tuning or rewriting kernels, and validating fixed-shape or InferenceX AgentX serving improvements.
category: kernel-opt
---

# Model Serving Optimization

Turn an AMD GPU trace into a complete kernel optimization campaign. Inventory
every material kernel, derive an attainable bound for its served shapes, and
close the largest recoverable gaps in descending end-to-end impact.

Read [CHECKLIST.md](CHECKLIST.md) and track every applicable item. Do not begin
from a known PR, copied tile table, or assumed bottleneck.

## Operating rules

1. Freeze a reproducible baseline before changing code.
2. Optimize the served path, not an isolated kernel name.
3. Cover all material kernels, but rank work by recoverable end-to-end time.
4. Derive an attainable roofline for the exact dtype, shape, layout,
   architecture, and launch regime; marketing peak is not the target.
5. State one causal hypothesis per experiment.
6. Use narrow dispatch guards and preserve a known-correct fallback.
7. Reject candidates whose predicted trace/counter movement does not occur.
8. Re-profile after every accepted change and follow the new bottleneck.

## Inputs and completion condition

Accept PyTorch/Chrome traces (`.json`, `.json.gz`), rocprof/rocprofv3
CSV/JSON/SQLite/counters, parsed `.xlsx`/`.csv` reports, and the associated
server command, source checkout, image, and benchmark results.

If only a trace is provided, infer what is safe and list missing provenance.
Ask only for information that blocks attribution or implementation.

Finish when every kernel above the agreed materiality threshold is:

- At or near its measured attainable roofline.
- Replaced, fused, overlapped, or removed.
- Below end-to-end noise after higher-impact changes.
- Documented as blocked by correctness, dependency, hardware, or source access.

## 1. Freeze the performance contract

Record model/checkpoint and quantization; GPU and ROCm; SGLang, AITER, Triton,
and image revisions; TP/EP/PP/DP; dtypes and layouts; attention/MoE/GDN/cache
backends; graph limits; MTP settings; workload; accuracy gate; and raw artifact
paths. A changed recipe, request set, acceptance policy, or scheduler limit
invalidates an A/B comparison.

## 2. Validate and normalize the trace

- Confirm GPU architecture, clocks/power mode, rank, capture window, warmup,
  profiler overhead, and whether graph replay hides child kernels.
- Split prefill, decode, verify, draft, draft-extend, communication, cache
  movement, and CPU/synchronization where possible.
- Aggregate kernel aliases without merging different shapes, dtypes, or paths.
- Recover actual shapes from trace args, dispatch source, instrumentation, or a
  controlled replay. Client concurrency is not kernel `M`.

## 3. Build the kernel ledger

For each material kernel record:

- Call count, total time, p50/p90, rank, stream, phase, and overlap.
- Shapes, strides, layouts, dtypes, padding, and topology.
- Owning source, call site, selector, backend, graph/eager path, and fallback.
- FLOPs, compulsory bytes, launch/sync cost, registers, LDS, waves, occupancy,
  and spills where measurable.
- Current time, attainable time, efficiency, recoverable time, and confidence.

Rank by:

`recoverable_time = calls * max(0, measured_time - attainable_time)`

## 4. Derive the attainable roofline

```text
compute_floor = useful_FLOPs / measured_or_verified_dtype_peak
memory_floor  = compulsory_bytes / measured_streaming_bandwidth
launch_floor  = measured_empty_or_minimal_launch_cost
dependency_floor = unavoidable_serial_or_collective_critical_path
attainable_time = max(compute_floor, memory_floor, launch_floor, dependency_floor)
```

Adjust for the achievable instruction mix, MFMA support, quant unpack/scales,
cache residency, reductions, atomics, barriers, occupancy, tails, and small
dimensions. Measure bandwidth and launch floors on the target device. For
distributed kernels include link limits and slowest-rank makespan. For irregular
attention/MoE separate useful work from padded and idle work.

Collect rocprof counters only to distinguish a concrete hypothesis: VALU/MFMA
utilization, HBM/L2/LDS traffic, occupancy, VGPR/SGPR, spills, barriers,
dependency stalls, or imbalance. Use unprofiled runs for final serving numbers.

## 5. Choose the intervention

Try in order:

1. Remove work: cache invariant metadata, reduce padding/conversion, reuse
   indices/scales/packed weights, or overlap safe work.
2. Find a better existing SGLang/AITER path: inspect selectors, operator
   registries, CK, Triton, HIP, and architecture-specific implementations.
   Benchmark candidates at exact production shapes.
3. Retune dispatch/config: tile, split-K, waves, pipeline, cache policy, dtype,
   stage-specific config, graph boundary, and measured crossover.
4. Fuse launch-bound adjacent operations.
5. Optimize the current kernel: memory access, vectorization, occupancy,
   scheduling, instruction selection, and redundant work.
6. Rewrite in Triton or HIP/C++ when existing implementations cannot close the
   proven roofline gap.
7. Rewrite in assembly only for a persistent, high-impact,
   architecture-specific gap.

### Assembly escalation

For gfx950/MI355X assembly development, **read and follow**
[`/home/yichiche/agent-box/skills/gfx950-asm-development/SKILL.md`](../gfx950-asm-development/SKILL.md).
Use its contract, ABI/metadata, build/disassembly, loader integration,
correctness, rocprof, and one-change-at-a-time workflow. Also read its
instruction-pattern and profiling references when applicable.

Do not apply gfx950 ISA or ABI assumptions to another architecture. For a
different AMD GPU, establish that architecture's ISA, ABI, instruction support,
measured ceilings, and build target before porting the method.

## 6. Preserve workload-specific behavior

For fixed workloads, sweep prefill/decode lengths, low-to-high live batch,
topologies, eager/graph, MTP off/on, and dispatch boundaries.

For AgentX, preserve the real multi-turn replay and record distributions:
context and output lengths, live batch, q_len, length skew, cache/state hit and
eviction, offload traffic, MTP shape mix and acceptance, failures, and completed
requests. Profile after warmup drain. Compare matched session/turn IDs when
replay timing changes the completion set.

Look specifically for:

- Context-linear KV/page/index construction.
- Uniform split-KV applied to mixed sequence lengths.
- Metadata rebuilt across layers.
- Cheap gather/repack that unlocks a much faster kernel.
- Draft/verify/draft-extend costs hidden inside MTP.
- Small-M MoE/GDN/projections below an empirical crossover.
- KV and recurrent-state eviction causing repeated prefill.
- Prefill chunks blocking decode and worsening TPOT tails.

## 7. Validate each change

- Independent operator reference across zero, tail, ragged, boundary, and
  neighboring shapes.
- Eager and graph replay, every supported dtype/layout/topology, exact dispatch
  and fallback boundaries, and kill switch.
- For paged/gather paths, CPU-reference index checks across shuffled page
  tables, page sizes, partial pages, and prefix-plus-extend.
- Repeated exact-shape microbenchmarks with controlled cache residency.
- Trace confirmation that the intended path and predicted counters moved.
- Fixed serving A/B and AgentX A/B when multi-turn is the target.
- Accuracy, MTP acceptance, slowest rank, failures, completed requests,
  TPOT/TTFT/E2E/interactivity p50/p90, and throughput per accelerator.

## Experiment record

```text
Observed symptom and served shapes:
Current / attainable time and roofline:
Recoverable end-to-end time:
Causal hypothesis:
Change and exact dispatch guard:
Predicted trace/counter movement:
Correctness and fallback checks:
Microbenchmark:
Fixed serving A/B:
AgentX A/B:
Decision: keep / revise / revert
```

Keep negative results. After an accepted change, capture a new trace, update the
ledger, and continue with the largest remaining recoverable gap.

## Final report

Report the workload and materiality threshold; complete kernel ledger; roofline
assumptions; changes and dispatch regions; per-kernel current/attainable/after
times; recovered GPU and end-to-end time; correctness and accuracy gates;
rejected/blocked work; remaining gaps; and the next bottleneck. Label broad
wins separately from workload-specific wins.
