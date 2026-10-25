#!/usr/bin/env python3
"""Benchmark arms side by side from bench_client.sh's JSON files, with the gate verdict.

usage: bench_table.py --dir /tmp/mono-bench --arms standard,arf,mono
                      [--il 8192] [--ol 1024] [--concs 1,4,8,16]
                      [--gate 10] [--gate-concs 1,4,8]
                      [--parity-concs 16] [--parity-band 2]

The last arm is the candidate. Its deltas are against each other arm. At
--gate-concs (the widths the monokernel serves) it must gain at least --gate
percent; at --parity-concs (past the widest width, where both arms run the
standard path) it must stay within +-parity-band percent. Every number is
bench_serving's median; a file holding several runs (bench_serving appends) is
read at its last line. A run that did not complete 10 x concurrency requests is
flagged.
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def load(path):
    with open(path) as f:
        lines = [line for line in f if line.strip()]
    return json.loads(lines[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="/tmp/mono-bench")
    parser.add_argument("--arms", required=True, help="comma list, candidate last")
    parser.add_argument("--il", type=int, default=8192)
    parser.add_argument("--ol", type=int, default=1024)
    parser.add_argument("--concs", default="1,4,8,16")
    parser.add_argument("--gate", type=float, default=10.0, help="required gain in percent")
    parser.add_argument("--gate-concs", default="1,4,8")
    parser.add_argument("--parity-concs", default="16")
    parser.add_argument("--parity-band", type=float, default=2.0)
    args = parser.parse_args()
    arms = args.arms.split(",")
    cand = arms[-1]
    concs = [int(c) for c in args.concs.split(",")]
    gate_concs = {int(c) for c in args.gate_concs.split(",") if c}
    parity_concs = {int(c) for c in args.parity_concs.split(",") if c}

    results = {}
    flags = []
    for c in concs:
        for arm in arms:
            path = os.path.join(args.dir, f"{arm}_c{c}_i{args.il}_o{args.ol}.json")
            if not os.path.exists(path):
                continue
            r = load(path)
            results[(arm, c)] = r
            if r.get("completed") != 10 * c:
                flags.append(f"{arm} c={c}: completed {r.get('completed')} of {10 * c}")

    cols = [f"{a} tok/s" for a in arms] + [f"{cand} vs {a}" for a in arms[:-1]]
    print(f"ISL {args.il} / OSL {args.ol}, median values\n")
    print("| c | " + " | ".join(cols) + " | TPOT ms (" + " / ".join(arms) + ") | TTFT ms (" + " / ".join(arms) + ") |")
    print("|---:|" + "---:|" * len(cols) + "---|---|")
    verdict = []
    for c in concs:
        if not any((a, c) in results for a in arms):
            continue
        tput = [results[(a, c)]["output_throughput"] if (a, c) in results else None for a in arms]
        tpot = [results[(a, c)]["median_tpot_ms"] if (a, c) in results else None for a in arms]
        ttft = [results[(a, c)]["median_ttft_ms"] if (a, c) in results else None for a in arms]
        cells = [f"{t:.2f}" if t is not None else "—" for t in tput]
        for i, a in enumerate(arms[:-1]):
            if tput[i] and tput[-1]:
                gain = (tput[-1] / tput[i] - 1) * 100
                cells.append(f"{gain:+.1f}%")
                if c in gate_concs:
                    verdict.append(
                        f"c={c} {cand} vs {a}: {gain:+.1f}% (gate +{args.gate:g}%) "
                        f"{'PASS' if gain >= args.gate else 'FAIL'}"
                    )
                elif c in parity_concs:
                    verdict.append(
                        f"c={c} {cand} vs {a}: {gain:+.1f}% (parity ±{args.parity_band:g}%) "
                        f"{'PASS' if abs(gain) <= args.parity_band else 'FAIL'}"
                    )
            else:
                cells.append("—")
        fmt = lambda xs: " / ".join(f"{x:.2f}" if x is not None else "—" for x in xs)  # noqa: E731
        print(f"| {c} | " + " | ".join(cells) + f" | {fmt(tpot)} | {fmt(ttft)} |")
    if verdict:
        print(f"\nVerdict on output throughput ({cand} against each arm)")
        for line in verdict:
            print("  " + line)
    for line in flags:
        print("  FLAG " + line)
    failed = any(line.endswith("FAIL") for line in verdict) or bool(flags)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
