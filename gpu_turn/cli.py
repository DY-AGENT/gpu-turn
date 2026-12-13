"""gpu-turn command line.

    gpu-turn run --vram 3000 --name train -- python train.py
    gpu-turn status
"""

from __future__ import annotations

import argparse
import datetime as _dt
import os
import subprocess
import sys
import time

from . import __version__
from .core import Queue, read_gpu_memory, wait_for_turn


def _log(msg: str) -> None:
    stamp = _dt.datetime.now().strftime("%H:%M:%S")
    print(f"[gpu-turn {stamp}] {msg}", file=sys.stderr, flush=True)


def _queue(args) -> Queue:
    return Queue(directory=args.dir, settle_seconds=args.settle, headroom_mib=args.headroom)


def cmd_run(args) -> int:
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        print("gpu-turn run: give a command after --", file=sys.stderr)
        return 2
    q = _queue(args)
    name = args.name or os.path.basename(command[0])
    job = q.enqueue(name, args.vram, priority=args.priority, gpu=args.gpu, command=" ".join(command))
    try:
        started = time.monotonic()
        wait_for_turn(q, job, poll=args.poll, timeout=args.timeout,
                      on_status=None if args.quiet else (lambda s: _log(f"{name}: {s}")))
        if not args.quiet:
            _log(f"{name}: starting after {time.monotonic() - started:.0f}s wait")
        env = dict(os.environ)
        if args.set_visible:
            env.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
        proc = subprocess.Popen(command, env=env)
        interrupts = 0
        try:
            while True:
                try:
                    return proc.wait()
                except KeyboardInterrupt:
                    # Ctrl+C already reached the child (same console); give it
                    # time to exit cleanly, and kill it on a second Ctrl+C.
                    interrupts += 1
                    if interrupts >= 2:
                        proc.kill()
        finally:
            if proc.poll() is None:
                proc.kill()
    except TimeoutError as exc:
        _log(f"{name}: gave up waiting ({exc})")
        return 124
    except KeyboardInterrupt:
        return 130
    except FileNotFoundError:
        print(f"gpu-turn run: command not found: {command[0]}", file=sys.stderr)
        return 127
    finally:
        q.finish(job)


def cmd_status(args) -> int:
    q = _queue(args)
    jobs = q.jobs()
    mem = read_gpu_memory(args.gpu)
    if mem:
        print(f"GPU {args.gpu}: {mem.free_mib:.0f} of {mem.total_mib:.0f} MiB free, headroom {args.headroom:.0f} MiB")
    else:
        print("no VRAM reading (nvidia-smi not found): jobs run one at a time")
    if not jobs:
        print("queue is empty")
        return 0
    now = time.time()
    print(f"{'status':<8} {'name':<20} {'vram':>8} {'prio':>4} {'gpu':>3} {'since':>8}  pid")
    for j in jobs:
        since = now - (j.started_at or j.queued_at)
        print(f"{j.status:<8} {j.name[:20]:<20} {j.vram_mib:>6.0f}Mi {j.priority:>4} {j.gpu:>3} {since:>7.0f}s  {j.pid}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="gpu-turn", description="Take turns on a shared GPU: wait until enough VRAM is free, then run.")
    ap.add_argument("--version", action="version", version=f"gpu-turn {__version__}")
    ap.add_argument("--dir", help="queue directory shared by all jobs (env GPU_TURN_DIR, default ~/.gpu-turn)")
    ap.add_argument("--headroom", type=float, default=float(os.environ.get("GPU_TURN_HEADROOM_MIB", 800)),
                    help="MiB always left free (default 800)")
    ap.add_argument("--settle", type=float, default=60.0,
                    help="seconds a started job's reservation is held while it allocates (default 60)")
    ap.add_argument("--gpu", type=int, default=0, help="GPU index (default 0)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="wait for a turn, then run a command")
    run.add_argument("--vram", type=float, required=True, metavar="MIB", help="peak VRAM the command needs, in MiB")
    run.add_argument("--name", help="label shown in status (default: command name)")
    run.add_argument("--priority", type=int, default=0, help="higher goes first (default 0)")
    run.add_argument("--timeout", type=float, help="give up after this many seconds of waiting (exit 124)")
    run.add_argument("--poll", type=float, default=2.0, help="seconds between checks (default 2)")
    run.add_argument("--set-visible", action="store_true", help="set CUDA_VISIBLE_DEVICES to --gpu if not set")
    run.add_argument("--quiet", "-q", action="store_true", help="no waiting messages")
    run.add_argument("command", nargs=argparse.REMAINDER, help="-- command [args...]")
    run.set_defaults(func=cmd_run)

    st = sub.add_parser("status", help="show the queue and free VRAM")
    st.set_defaults(func=cmd_status)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

