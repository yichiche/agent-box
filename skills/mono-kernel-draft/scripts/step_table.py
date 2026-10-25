#!/usr/bin/env python3
"""One decode step's kernels from a torch-profiler trace, grouped by the work they do.

  step_table.py summary TRACE [options]
  step_table.py compare STANDARD_TRACE MONO_TRACE [options]

TRACE is a path or glob of one rank's trace, e.g. ``<dir>/*-TP-0-DECODE.trace.json.gz``
from SGLang's /start_profile with profile_by_stage. Under a full CUDA graph the
profiler keeps the graph's kernels for one replay while eager kernels (sampling,
bookkeeping) repeat every profiled step, so cut one step with --window and confirm
it with --expect.

Options:
  --rules FILE     Python file defining RULES = [(label, regex), ...] (first match
                   wins) and optionally classify(names, i) -> label or None for rules
                   that need the neighbouring kernels (see rules_qwen35_fp8.py).
                   Default: generic SGLang-on-ROCm rules.
  --window A,B     keep kernels from the first match of regex A to the last match of
                   regex B. Default "vocab_parallel_embedding,^Cijk_" (the embedding to
                   the LM head GEMM); "none" keeps the whole trace.
  --outside REGEX  also count kernels that match REGEX outside the window, e.g. step
                   barriers that run before the embedding.
  --expect RE=N    report whether N kernels inside the window match RE. Pick a
                   kernel that runs once a layer, e.g. smallm_router=60 (one router
                   per layer) or paged_attention_ll4mi_QKV=15 (paged attention also
                   launches a reduce kernel, so plain "paged_attention" counts 30).
                   Repeatable.
  --top N          also list the N longest kernels of each trace.

Exit status is 1 when an --expect check fails, so a wrong window is not missed.
"""

from __future__ import annotations

import argparse
import collections
import glob
import gzip
import importlib.util
import json
import re
import sys

DEFAULT_RULES = [
    ("step barriers", r"_phase_\d|barrier"),
    (
        "all-reduce (and fused norm / quant)",
        r"allreduce|all_reduce|ar_ll|cross_device_reduce|nccl|rccl|all_gather|reduce_scatter",
    ),
    ("MoE router and experts", r"moe|expert|topk|router|smallm_f8|fused_experts|align_block"),
    (
        "attention core and prep",
        r"paged_attention|attention|attn|fmha|mla_|rope|rotary|kvcache|kv_cache|store_kv|set_kv",
    ),
    (
        "linear attention / SSM",
        r"conv1d|gated_delta|recurrent|mamba|selective_scan|qkvzba|_delta_kernel|_conv_kernel",
    ),
    (
        "norm and quant",
        r"rmsnorm|layernorm|layer_norm|norm_quant|scaled_quant|per_token_quant|per_group|quant",
    ),
    (
        "dense GEMM / GEMV",
        r"blockscale|preshuffle|gemm|Gemm|Cijk|matmul|wv_splitk|splitk|gemv|_wg_kernel",
    ),
    ("embedding, sampling, logits", r"embedding|sampl|argmax|logits|softmax"),
    (
        "elementwise and copies",
        r"elementwise|vectorized|copy|index|fill|cat|reduce_kernel|sigmoid|silu|mul|add",
    ),
]
OTHER = "other"


def load_rules(path):
    if not path:
        return DEFAULT_RULES, None
    spec = importlib.util.spec_from_file_location("step_rules", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(mod.RULES), getattr(mod, "classify", None)


def load_kernels(pattern):
    paths = sorted(glob.glob(pattern))
    if not paths:
        sys.exit(f"no trace matches {pattern}")
    path = paths[0]
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        trace = json.load(f)
    events = trace["traceEvents"] if isinstance(trace, dict) else trace
    kernels = [
        e
        for e in events
        if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_op", "Kernel")
    ]
    return path, sorted(kernels, key=lambda e: e["ts"])


def cut(kernels, window):
    if window == "none":
        return 0, len(kernels) - 1
    first, last = window.split(",", 1)
    starts = [i for i, e in enumerate(kernels) if re.search(first, e["name"])]
    ends = [i for i, e in enumerate(kernels) if re.search(last, e["name"])]
    if not starts or not ends or ends[-1] < starts[0]:
        sys.exit(
            f"window {window!r} not found: start matches {len(starts)}, "
            f"end matches {len(ends)}. Pass --window A,B or --window none."
        )
    return starts[0], ends[-1]


def label_of(names, i, rules, classify):
    if classify is not None:
        got = classify(names, i)
        if got:
            return got
    for label, pattern in rules:
        if re.search(pattern, names[i]):
            return label
    return OTHER


def tally(pattern, args, rules, classify):
    path, kernels = load_kernels(pattern)
    lo, hi = cut(kernels, args.window)
    inside = kernels[lo : hi + 1]
    names = [e["name"] for e in inside]
    rows = collections.defaultdict(lambda: [0, 0.0])
    for i, e in enumerate(inside):
        row = rows[label_of(names, i, rules, classify)]
        row[0] += 1
        row[1] += float(e.get("dur", 0))
    if args.outside:
        outside = kernels[:lo] + kernels[hi + 1 :]
        out_names = [e["name"] for e in outside]
        for i, e in enumerate(outside):
            if re.search(args.outside, e["name"]):
                row = rows[label_of(out_names, i, rules, classify)]
                row[0] += 1
                row[1] += float(e.get("dur", 0))
    ok = True
    checks = []
    for item in args.expect:
        pattern_re, want = item.rsplit("=", 1)
        got = sum(1 for n in names if re.search(pattern_re, n))
        good = got == int(want)
        ok &= good
        checks.append(f"  expect {pattern_re}={want}: got {got} {'OK' if good else 'MISMATCH'}")
    longest = collections.Counter()
    counts = collections.Counter()
    for e in inside:
        longest[e["name"]] += float(e.get("dur", 0))
        counts[e["name"]] += 1
    return {
        "path": path,
        "rows": rows,
        "checks": checks,
        "ok": ok,
        "longest": longest,
        "counts": counts,
        "window_us": sum(float(e.get("dur", 0)) for e in inside),
    }


def order(rules, *tables):
    labels = []
    for label, _ in rules:
        if label not in labels:
            labels.append(label)
    seen = set().union(*(t["rows"].keys() for t in tables))
    return [label for label in labels if label in seen] + sorted(
        seen - set(labels) - {OTHER}
    ) + ([OTHER] if OTHER in seen else [])


def header(name, table):
    print(f"{name}: {table['path']}")
    for line in table["checks"]:
        print(line)


def top(name, table, n):
    if not n:
        return
    print(f"\n{name}: {n} longest kernels in the window")
    for kname, us in table["longest"].most_common(n):
        print(f"  {us:9.1f} us  n={table['counts'][kname]:4d}  {kname[:110]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("summary", "compare"))
    parser.add_argument("traces", nargs="+")
    parser.add_argument("--rules")
    parser.add_argument("--window", default="vocab_parallel_embedding,^Cijk_")
    parser.add_argument("--outside")
    parser.add_argument("--expect", action="append", default=[])
    parser.add_argument("--top", type=int, default=0)
    args = parser.parse_args()
    rules, classify = load_rules(args.rules)
    want = 1 if args.mode == "summary" else 2
    if len(args.traces) != want:
        sys.exit(f"{args.mode} takes {want} trace(s)")
    tables = [tally(t, args, rules, classify) for t in args.traces]
    names = ["trace"] if want == 1 else ["standard", "mono"]
    for name, table in zip(names, tables):
        header(name, table)
    print()
    if want == 1:
        (t,) = tables
        print("| Work | Kernels | µs |")
        print("|---|---:|---:|")
        for label in order(rules, t):
            n, us = t["rows"][label]
            print(f"| {label} | {n} | {us:.1f} |")
        print(f"| step | {sum(r[0] for r in t['rows'].values())} | {sum(r[1] for r in t['rows'].values()):.0f} |")
    else:
        std, mono = tables
        print("| Work | Standard (kernels / µs) | Mono (kernels / µs) | Δ µs |")
        print("|---|---|---|---:|")
        for label in order(rules, std, mono):
            s = std["rows"].get(label, [0, 0.0])
            m = mono["rows"].get(label, [0, 0.0])
            print(f"| {label} | {s[0]} / {s[1]:.1f} | {m[0]} / {m[1]:.1f} | {m[1] - s[1]:+.1f} |")
        sn, su = sum(r[0] for r in std["rows"].values()), sum(r[1] for r in std["rows"].values())
        mn, mu = sum(r[0] for r in mono["rows"].values()), sum(r[1] for r in mono["rows"].values())
        print(f"| step | {sn} / {su:.0f} | {mn} / {mu:.0f} | {mu - su:+.0f} |")
    for name, table in zip(names, tables):
        top(name, table, args.top)
    print(
        "\nThe window's µs plus sampling (~0.4 ms) should be close to the median TPOT "
        "measured at the same batch; if not, the profile is not that batch."
    )
    sys.exit(0 if all(t["ok"] for t in tables) else 1)


if __name__ == "__main__":
    main()
