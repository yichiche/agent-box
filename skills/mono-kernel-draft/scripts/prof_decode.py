#!/usr/bin/env python3
"""Profile decode steps at a fixed batch: ROWS requests decode seeded random prompts.

usage: prof_decode.py --tag mono-v7 [--url http://127.0.0.1:25000] [--out-root /tmp/mono-prof]
                      [--rows 8] [--isl 8192] [--new 4000] [--steps 20] [--settle 15]
                      [--id-lo 1000] [--id-hi 30000]

Request i always sends the same token ids (random.Random(i)), so every arm decodes
the same batch. --settle waits for all prefills to finish before profiling starts;
--new keeps every request decoding through the profiled steps. The traces land in
<out-root>/<tag>/ as *-TP-<rank>-DECODE.trace.json.gz. Check the batch afterwards:
the step's forward time from step_table.py plus ~0.4 ms of sampling should match
the median TPOT measured at concurrency ROWS.
"""

from __future__ import annotations

import argparse
import random
import threading
import time

import requests


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:25000")
    parser.add_argument("--out-root", default="/tmp/mono-prof")
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--isl", type=int, default=8192)
    parser.add_argument("--new", type=int, default=4000)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--settle", type=float, default=15.0)
    parser.add_argument("--id-lo", type=int, default=1000)
    parser.add_argument("--id-hi", type=int, default=30000, help="below the vocab size")
    args = parser.parse_args()

    def generate(i):
        rng = random.Random(i)
        ids = [rng.randrange(args.id_lo, args.id_hi) for _ in range(args.isl)]
        params = {"max_new_tokens": args.new, "temperature": 0, "ignore_eos": True}
        requests.post(
            args.url + "/generate",
            json={"input_ids": ids, "sampling_params": params},
            timeout=3600,
        )

    threads = [threading.Thread(target=generate, args=(i,)) for i in range(args.rows)]
    for t in threads:
        t.start()
    time.sleep(args.settle)
    out = f"{args.out_root}/{args.tag}"
    r = requests.post(
        args.url + "/start_profile",
        json={
            "output_dir": out,
            "num_steps": args.steps,
            "profile_by_stage": True,
            "profile_stages": ["decode"],
            "activities": ["GPU"],
        },
        timeout=900,
    )
    print(r.status_code, r.text[:200], flush=True)
    for t in threads:
        t.join()
    print(f"traces: {out}")


if __name__ == "__main__":
    main()
