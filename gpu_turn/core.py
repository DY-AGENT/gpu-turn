"""File-based GPU queue: jobs wait their turn until enough VRAM is free.

State lives in one directory (default ``~/.gpu-turn``), one JSON file per job,
guarded by a lock file. Any process on the machine that uses the same
directory takes part in the queue; nothing runs in the background.
"""

from __future__ import annotations

import errno
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Callable, Iterator, Optional

DEFAULT_DIR = os.path.join(os.path.expanduser("~"), ".gpu-turn")


def state_dir() -> str:
    return os.environ.get("GPU_TURN_DIR") or DEFAULT_DIR


# --------------------------------------------------------------------------
# process liveness

def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return ctypes.get_last_error() == 5  # access denied => exists
        try:
            code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except OSError as exc:
        return exc.errno == errno.EPERM
    return True


# --------------------------------------------------------------------------
# GPU memory

@dataclass
class GpuMemory:
    total_mib: float
    free_mib: float


def read_gpu_memory(gpu: int = 0) -> Optional[GpuMemory]:
    """Free/total MiB of one GPU via nvidia-smi.

    ``GPU_TURN_FAKE_FREE_MIB`` (optionally ``GPU_TURN_FAKE_TOTAL_MIB``) replaces
    the reading, for tests and for machines without NVIDIA GPUs.
    """
    fake = os.environ.get("GPU_TURN_FAKE_FREE_MIB")
    if fake:
        free = float(fake)
        return GpuMemory(float(os.environ.get("GPU_TURN_FAKE_TOTAL_MIB", free)), free)
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, f"--id={gpu}", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=True,
        ).stdout.strip()
        total, free = (float(x) for x in out.splitlines()[0].split(","))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None
    return GpuMemory(total, free)


# --------------------------------------------------------------------------
# lock

class Lock:
    """Cross-process lock using exclusive file creation, with stale-lock recovery."""

    def __init__(self, path: str, timeout: float = 30.0):
        self.path = path
        self.timeout = timeout

    def __enter__(self) -> "Lock":
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
                return self
            except FileExistsError:
                if self._stale():
                    self._remove()
                    continue
                if time.monotonic() > deadline:
                    raise TimeoutError(f"could not lock {self.path}")
                time.sleep(0.05)

    def _stale(self) -> bool:
        try:
            with open(self.path, encoding="utf-8") as fh:
                pid = int(fh.read().strip() or 0)
            age = time.time() - os.path.getmtime(self.path)
        except (OSError, ValueError):
            return False
        return not pid_alive(pid) or age > 120

    def _remove(self) -> None:
        try:
            os.remove(self.path)
        except FileNotFoundError:
            pass

    def __exit__(self, *exc) -> None:
        self._remove()


# --------------------------------------------------------------------------
# jobs

@dataclass
class Job:
    id: str
    name: str
    pid: int
    vram_mib: float
    priority: int = 0
    gpu: int = 0
    status: str = "waiting"  # waiting | running
    queued_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    command: str = ""

    def sort_key(self):
        return (-self.priority, self.queued_at, self.id)


class Queue:
    def __init__(self, directory: Optional[str] = None, settle_seconds: float = 60.0,
                 headroom_mib: float = 800.0, reader: Callable[[int], Optional[GpuMemory]] = read_gpu_memory):
        self.dir = directory or state_dir()
        self.jobs_dir = os.path.join(self.dir, "jobs")
        os.makedirs(self.jobs_dir, exist_ok=True)
        self.settle = settle_seconds
        self.headroom = headroom_mib
        self.reader = reader

    # -- storage
    def _lock(self) -> Lock:
        return Lock(os.path.join(self.dir, "queue.lock"))

    def _path(self, job_id: str) -> str:
        return os.path.join(self.jobs_dir, f"{job_id}.json")

    def _write(self, job: Job) -> None:
        tmp = self._path(job.id) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(asdict(job), fh)
        os.replace(tmp, self._path(job.id))

    def _iter(self) -> Iterator[Job]:
        for entry in os.listdir(self.jobs_dir):
            if not entry.endswith(".json"):
                continue
            try:
                with open(os.path.join(self.jobs_dir, entry), encoding="utf-8") as fh:
                    job = Job(**json.load(fh))
            except (OSError, ValueError, TypeError):
                continue
            yield job  # yielded after the file is closed (Windows cannot delete open files)

    def jobs(self, clean: bool = True) -> list[Job]:
        """All live jobs, sorted by turn. Jobs whose process died are removed."""
        alive = []
        for job in self._iter():
            if clean and not pid_alive(job.pid):
                self._drop(job.id)
                continue
            alive.append(job)
        return sorted(alive, key=Job.sort_key)

    def _drop(self, job_id: str) -> None:
        try:
            os.remove(self._path(job_id))
        except FileNotFoundError:
            pass
        except PermissionError:
            pass  # briefly held by another reader (Windows); removed on a later pass

    # -- queue operations
    def enqueue(self, name: str, vram_mib: float, priority: int = 0, gpu: int = 0,
                command: str = "", pid: Optional[int] = None) -> Job:
        job = Job(id=f"{time.time_ns():020d}-{uuid.uuid4().hex[:6]}", name=name, pid=pid or os.getpid(),
                  vram_mib=float(vram_mib), priority=priority, gpu=gpu, command=command)
        with self._lock():
            # Windows clocks can tick only every ~15 ms, so two jobs may get the same time.
            # Keep arrival times strictly increasing so the queue stays first come, first served.
            latest = max((j.queued_at for j in self._iter()), default=0.0)
            job.queued_at = max(time.time(), latest + 1e-5)
            self._write(job)
        return job

    def finish(self, job: Job) -> None:
        with self._lock():
            self._drop(job.id)

    def available_mib(self, gpu: int, jobs: list[Job]) -> Optional[float]:
        """Free VRAM minus memory promised to jobs that started recently.

        A job that just started may not have allocated its memory yet, so its
        reservation is held back for ``settle_seconds``.
        """
        mem = self.reader(gpu)
        if mem is None:
            return None
        now = time.time()
        pending = sum(j.vram_mib for j in jobs
                      if j.status == "running" and j.gpu == gpu and j.started_at and now - j.started_at < self.settle)
        return mem.free_mib - pending - self.headroom

    def try_start(self, job: Job) -> tuple[bool, str]:
        """Start ``job`` if it is its turn and the memory is there."""
        with self._lock():
            jobs = self.jobs()
            waiting = [j for j in jobs if j.status == "waiting" and j.gpu == job.gpu]
            if not any(j.id == job.id for j in waiting):
                return False, "job is not in the queue"
            if waiting[0].id != job.id:
                ahead = [j.name for j in waiting[:waiting.index(next(j for j in waiting if j.id == job.id))]]
                return False, f"waiting behind {', '.join(ahead)}"
            avail = self.available_mib(job.gpu, jobs)
            if avail is None:
                # no GPU reading: run one job at a time
                if any(j.status == "running" and j.gpu == job.gpu for j in jobs):
                    return False, "no VRAM reading; waiting for the running job to finish"
            elif avail < job.vram_mib:
                return False, f"needs {job.vram_mib:.0f} MiB, {max(0.0, avail):.0f} MiB usable now"
            job.status = "running"
            job.started_at = time.time()
            self._write(job)
            return True, "started"


def wait_for_turn(queue: Queue, job: Job, poll: float = 2.0, timeout: Optional[float] = None,
                  on_status: Optional[Callable[[str], None]] = None) -> None:
    deadline = None if timeout is None else time.monotonic() + timeout
    last = None
    while True:
        ok, why = queue.try_start(job)
        if ok:
            return
        if why != last and on_status:
            on_status(why)
        last = why
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError(why)
        time.sleep(poll)
