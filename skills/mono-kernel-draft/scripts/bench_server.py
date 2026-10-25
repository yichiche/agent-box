#!/usr/bin/env python3
"""Launch one benchmark arm with the flags of the model's e2e server module.

The model, env and server args come from ``<repo>/test/e2e/<server-module>.py``
(MODEL, ENV, ARGS: what the gates test), so the benchmark serves what was
validated. The arms differ by one flag only:

  standard  ARGS
  arf       ARGS + --enable-aiter-allreduce-fusion  (the fair baseline: the
            monokernel uses aiter's fused all-reduce itself)
  mono      ARGS + MONO_FLAGS (default "--monokernel-backend amd"; newer SGLang
            spells it "--enable-amd-monokernel")

usage: bench_server.py --repo /sgl-workspace/sgl-amd-mono \
         --server-module qwen35_a17b_fp8_server --arm mono --gpus 4,5,6,7 \
         [--port 25000] [--pythonpath DIR] [--dry-run] [-- extra sglang args]

It refuses GPUs that already serve an SGLang server, starts from /tmp (a cwd
with stale aiter/ or sglang/ checkouts shadows the installed packages), and
execs the server in the foreground. Run it under `docker exec -d ... > log 2>&1`.
Any env workaround (for example a sitecustomize shim on --pythonpath) applies
to every arm, so the arms differ only by the flag above.
"""

from __future__ import annotations

import argparse
import importlib
import os
import shlex
import sys

ARM_FLAGS = {
    "standard": [],
    "arf": ["--enable-aiter-allreduce-fusion"],
}


def busy(devices: set[str]) -> list[str]:
    hits = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\x00", b" ").decode(errors="replace")
            if "sglang.launch_server" not in cmd and "sglang/launch_server" not in cmd:
                continue
            with open(f"/proc/{pid}/environ", "rb") as f:
                env = f.read().split(b"\x00")
        except OSError:
            continue
        for item in env:
            if item.startswith(b"CUDA_VISIBLE_DEVICES="):
                theirs = set(item.split(b"=", 1)[1].decode().split(","))
                if devices & theirs:
                    hits.append(f"pid {pid} on GPUs {sorted(devices & theirs)}")
    return hits


def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1 :]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--server-module", required=True, help="module in <repo>/test/e2e")
    parser.add_argument("--arm", required=True, choices=("standard", "arf", "mono"))
    parser.add_argument("--gpus", required=True, help="CUDA_VISIBLE_DEVICES, e.g. 4,5,6,7")
    parser.add_argument("--port", type=int, default=25000)
    parser.add_argument("--mono-flags", default=os.environ.get("MONO_FLAGS", "--monokernel-backend amd"))
    parser.add_argument("--pythonpath", action="append", default=[], help="prepend to PYTHONPATH")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    sys.path.insert(0, os.path.join(args.repo, "test", "e2e"))
    mod = importlib.import_module(args.server_module)
    model = mod.MODEL
    env_add = dict(getattr(mod, "ENV", {}))
    server_args = list(mod.ARGS)

    flags = ARM_FLAGS.get(args.arm) or shlex.split(args.mono_flags)
    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        model,
        *server_args,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        *([] if "--watchdog-timeout" in server_args + extra else ["--watchdog-timeout", "600"]),
        *flags,
        *extra,
    ]
    env = {**os.environ, **env_add, "CUDA_VISIBLE_DEVICES": args.gpus}
    if args.pythonpath:
        env["PYTHONPATH"] = os.pathsep.join(args.pythonpath + [env.get("PYTHONPATH", "")]).rstrip(os.pathsep)

    print("env:", " ".join(f"{k}={v}" for k, v in {**env_add, "CUDA_VISIBLE_DEVICES": args.gpus}.items()))
    if args.pythonpath:
        print("PYTHONPATH:", env["PYTHONPATH"])
    print("cmd:", shlex.join(cmd), flush=True)
    if args.dry_run:
        return
    hits = busy(set(args.gpus.split(",")))
    if hits:
        sys.exit("refusing: " + "; ".join(hits))
    os.chdir("/tmp")
    os.execve(sys.executable, cmd, env)


if __name__ == "__main__":
    main()
