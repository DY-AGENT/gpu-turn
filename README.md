# gpu-turn

[![tests](https://github.com/DY-AGENT/gpu-turn/actions/workflows/test.yml/badge.svg)](https://github.com/DY-AGENT/gpu-turn/actions/workflows/test.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Run several GPU jobs on one machine without "CUDA out of memory": each job waits its turn until enough VRAM is free.**

You have one GPU and many things that want it: a local LLM server, a fine-tuning run, an image generator, a nightly benchmark, a few coding agents that each launch their own models. Started at the same time, they crash each other. `gpu-turn` puts a polite queue in front of them:

```bash
gpu-turn run --vram 3000 --name llm -- llama-server -m model.gguf -ngl 99
gpu-turn run --vram 5500 --name train -- python train.py
gpu-turn run --vram 2000 --name sd --priority 5 -- python make_images.py
```

Each command waits until it is first in line **and** the GPU has `--vram` MiB free (plus a safety margin), then runs. Small jobs that fit side by side run together; big ones wait.

- **No daemon, no server, no dependencies.** Queue state is a folder of small JSON files; any process that points at the same folder takes part.
- Works on Windows, Linux and macOS, Python 3.10+.
- Reads free memory from `nvidia-smi`. Without it, jobs simply run one at a time.
- Crashed or killed jobs are noticed (their process is gone) and removed from the queue automatically.
- Exit code of your command is passed through, so it drops into scripts and CI.

## Install

```bash
pip install git+https://github.com/DY-AGENT/gpu-turn
```

## Commands

```console
$ gpu-turn status
GPU 0: 3484 of 8151 MiB free, headroom 800 MiB
status   name                     vram prio gpu    since  pid
running  llm                    3000Mi    0   0     412s  18324
waiting  train                  5500Mi    0   0      95s  20112
```

`gpu-turn run [options] -- COMMAND...`

| Option | Meaning | Default |
| --- | --- | --- |
| `--vram MIB` | peak VRAM the command needs (required) | |
| `--name` | label in `status` | command name |
| `--priority N` | higher numbers go first | 0 |
| `--timeout S` | give up after S seconds of waiting (exit code 124) | wait forever |
| `--set-visible` | set `CUDA_VISIBLE_DEVICES` to `--gpu` | off |
| `-q` | no waiting messages | off |

Global options (before `run` / `status`):

| Option | Meaning | Default |
| --- | --- | --- |
| `--headroom MIB` | always leave this much free (env `GPU_TURN_HEADROOM_MIB`) | 800 |
| `--settle S` | how long a just-started job's reservation is held while it allocates | 60 |
| `--gpu N` | which GPU to watch | 0 |
| `--dir PATH` | queue folder (env `GPU_TURN_DIR`) | `~/.gpu-turn` |

## How the turn is decided

1. Jobs are ordered by priority (high first), then by arrival time.
2. Only the job at the front may start. It starts when
   `free VRAM − headroom − (reservations of jobs started in the last --settle seconds) ≥ its --vram`.
3. The settle window matters: a job that just started has usually not allocated its memory yet, so `nvidia-smi` still shows it as free. Holding the reservation for a minute stops the next job from jumping into memory that is about to be taken.

Not sure how much VRAM a llama.cpp model needs? [gguf-fit](https://github.com/DY-AGENT/gguf-fit) estimates it from the model file.

## From Python

```python
from gpu_turn import Queue, wait_for_turn

q = Queue()
job = q.enqueue("my-eval", vram_mib=2500)
try:
    wait_for_turn(q, job)
    run_my_gpu_work()
finally:
    q.finish(job)
```

## Limits

- It is cooperative: programs that are not started through `gpu-turn` still use memory. That is fine, since their usage shows up in the free-memory reading, but they do not wait in line.
- `--vram` is your estimate of the peak. If a job uses more than it declared, a later job can still run out of memory.
- One machine only; the queue folder must be on a local disk (network file systems may not honour exclusive file creation).

## License

MIT
