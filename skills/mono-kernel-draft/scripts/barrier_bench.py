#!/usr/bin/env python3
"""Cost of one step barrier under a CUDA graph, on TP GPUs.

usage: CUDA_VISIBLE_DEVICES=4,5,6,7 python3 barrier_bench.py \
         --module sgl_amd_mono.qwen35_a17b_fp8.gfx950.barrier [--tp 4] [--phases 0,1] \
         [--steps 200] [--per-step 2]

--module names a module with a PhaseRuntime(rank, group, device, deadline_s)
that has advance(), enter(kind) and close(), as qwen35_a17b_fp8's barrier.py
does. One captured step is advance() and enter(k) for each k in --phases; the
script replays it and prints the time per barrier, and that time x --per-step
(the barriers your step design runs). Set SGLANG_AMD_MONO_BARRIER_GRID or the
module's own knob to compare grids: on MI355X TP4, 256 polling CTAs cost
300-344 µs a barrier and one CTA 4-9 µs. A phase sequence that writes a slot
twice without the other phase in between (e.g. --phases 1,1) can stall until
the guard's deadline and fault instead of printing a time.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import time


def run(rank, args):
    import torch
    import torch.distributed as dist

    dist.init_process_group("gloo", rank=rank, world_size=args.tp)
    torch.cuda.set_device(rank)
    mod = importlib.import_module(args.module)
    phases = [int(k) for k in args.phases.split(",")]
    rt = mod.PhaseRuntime(rank, dist.group.WORLD, torch.device("cuda", rank), 30.0)

    def step():
        rt.advance()
        for k in phases:
            rt.enter(k)

    for _ in range(5):
        step()
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    torch.cuda.synchronize()
    dist.barrier()
    for _ in range(10):
        graph.replay()
    torch.cuda.synchronize()
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(args.steps):
        graph.replay()
    torch.cuda.synchronize()
    per = (time.perf_counter() - t0) / (args.steps * len(phases)) * 1e6
    if rank == 0:
        grid = getattr(mod, "GRID", "?")
        print(
            f"grid={grid} per_barrier={per:.1f} us, x{args.per_step} a step = "
            f"{per * args.per_step / 1000:.3f} ms",
            flush=True,
        )
    rt.close()
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--module", required=True)
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--phases", default="0,1")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--per-step", type=int, default=2)
    parser.add_argument("--port", default="29560")
    args = parser.parse_args()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if len([d for d in visible.split(",") if d]) < args.tp:
        sys.exit("set CUDA_VISIBLE_DEVICES to free GPUs (see /gpu-status): this spawns one rank per GPU")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", args.port)
    import torch.multiprocessing as mp

    mp.spawn(run, args=(args,), nprocs=args.tp)


if __name__ == "__main__":
    main()
