import io
import os
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout

from gpu_turn.cli import main
from gpu_turn.core import GpuMemory, Lock, Queue, pid_alive

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fixed(free):
    return lambda gpu: GpuMemory(8000, free)


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def q(self, free=8000, **kw):
        kw.setdefault("headroom_mib", 0)
        return Queue(self.tmp.name, reader=fixed(free), **kw)

    def test_first_job_starts_when_memory_free(self):
        q = self.q(free=4000)
        job = q.enqueue("a", 3000)
        self.assertEqual(q.try_start(job), (True, "started"))
        self.assertEqual(q.jobs()[0].status, "running")

    def test_waits_for_memory(self):
        q = self.q(free=2000)
        job = q.enqueue("big", 3000)
        ok, why = q.try_start(job)
        self.assertFalse(ok)
        self.assertIn("needs 3000 MiB", why)

    def test_headroom_is_kept(self):
        q = self.q(free=3500, headroom_mib=800)
        self.assertFalse(q.try_start(q.enqueue("a", 3000))[0])

    def test_fifo_order(self):
        q = self.q()
        first = q.enqueue("first", 1000)
        second = q.enqueue("second", 1000)
        ok, why = q.try_start(second)
        self.assertFalse(ok)
        self.assertIn("first", why)
        self.assertTrue(q.try_start(first)[0])
        self.assertTrue(q.try_start(second)[0])

    def test_fifo_order_when_the_clock_stands_still_or_goes_back(self):
        q = self.q()
        first = q.enqueue("first", 1)
        first.queued_at += 100  # as if the clock was set back after this job arrived
        q._write(first)
        later = [q.enqueue(str(i), 1) for i in range(20)]
        self.assertEqual([j.id for j in q.jobs()], [j.id for j in [first] + later])

    def test_priority_jumps_queue(self):
        q = self.q()
        normal = q.enqueue("normal", 1000)
        urgent = q.enqueue("urgent", 1000, priority=5)
        self.assertFalse(q.try_start(normal)[0])
        self.assertTrue(q.try_start(urgent)[0])

    def test_recent_start_reservation_is_held(self):
        q = self.q(free=5000, settle_seconds=60)
        a = q.enqueue("a", 3000)
        self.assertTrue(q.try_start(a)[0])
        # a has not allocated yet, so free memory still reads 5000; b must wait
        b = q.enqueue("b", 3000)
        self.assertFalse(q.try_start(b)[0])
        q.settle = 0
        self.assertTrue(q.try_start(b)[0])

    def test_dead_jobs_are_cleaned(self):
        q = self.q()
        proc = subprocess.Popen([sys.executable, "-c", "pass"])
        proc.wait()
        q.enqueue("ghost", 1000, pid=proc.pid)
        self.assertEqual(q.jobs(), [])

    def test_no_gpu_reading_runs_one_at_a_time(self):
        q = Queue(self.tmp.name, reader=lambda gpu: None, headroom_mib=0)
        a = q.enqueue("a", 1)
        b = q.enqueue("b", 1)
        self.assertTrue(q.try_start(a)[0])
        self.assertFalse(q.try_start(b)[0])
        q.finish(a)
        self.assertTrue(q.try_start(b)[0])

    def test_pid_alive(self):
        self.assertTrue(pid_alive(os.getpid()))
        self.assertFalse(pid_alive(0))

    def test_stale_lock_is_recovered(self):
        path = os.path.join(self.tmp.name, "x.lock")
        proc = subprocess.Popen([sys.executable, "-c", "pass"])
        proc.wait()
        with open(path, "w") as fh:
            fh.write(str(proc.pid))
        with Lock(path, timeout=2):
            pass
        self.assertFalse(os.path.exists(path))


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = dict(os.environ, GPU_TURN_DIR=self.tmp.name, GPU_TURN_FAKE_FREE_MIB="4000",
                        PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))

    def tearDown(self):
        self.tmp.cleanup()

    def _spawn(self, name, vram, seconds, log):
        code = f"import time; open({log!r}, 'a').write('start {name} %f\\n' % time.time()); time.sleep({seconds}); open({log!r}, 'a').write('end {name} %f\\n' % time.time())"
        return subprocess.Popen(
            [sys.executable, "-m", "gpu_turn", "--headroom", "0", "--settle", "30", "run", "-q", "--poll", "0.1",
             "--vram", str(vram), "--name", name, "--", sys.executable, "-c", code],
            env=self.env, cwd=ROOT)

    def test_two_big_jobs_do_not_overlap(self):
        log = os.path.join(self.tmp.name, "log.txt")
        a = self._spawn("a", 3000, 1.0, log)
        time.sleep(0.5)
        b = self._spawn("b", 3000, 0.2, log)
        self.assertEqual(a.wait(30), 0)
        self.assertEqual(b.wait(30), 0)
        with open(log) as fh:
            events = [line.split() for line in fh]
        order = [f"{kind} {name}" for kind, name, _ in events]
        self.assertEqual(order, ["start a", "end a", "start b", "end b"])

    def test_small_jobs_share_the_gpu(self):
        log = os.path.join(self.tmp.name, "log.txt")
        a = self._spawn("a", 1500, 1.5, log)
        time.sleep(0.5)
        b = self._spawn("b", 1500, 0.2, log)
        self.assertEqual(a.wait(30), 0)
        self.assertEqual(b.wait(30), 0)
        with open(log) as fh:
            order = [" ".join(line.split()[:2]) for line in fh]
        self.assertEqual(order, ["start a", "start b", "end b", "end a"])

    def test_exit_code_is_passed_through_and_queue_emptied(self):
        p = subprocess.run([sys.executable, "-m", "gpu_turn", "run", "-q", "--vram", "10", "--",
                            sys.executable, "-c", "raise SystemExit(7)"], env=self.env, cwd=ROOT)
        self.assertEqual(p.returncode, 7)
        self.assertEqual(os.listdir(os.path.join(self.tmp.name, "jobs")), [])

    def test_timeout(self):
        p = subprocess.run([sys.executable, "-m", "gpu_turn", "run", "-q", "--timeout", "0.3", "--poll", "0.1",
                            "--vram", "99999", "--", sys.executable, "-c", "pass"], env=self.env, cwd=ROOT)
        self.assertEqual(p.returncode, 124)

    def test_status(self):
        os.environ["GPU_TURN_FAKE_FREE_MIB"] = "4000"
        try:
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(main(["--dir", self.tmp.name, "status"]), 0)
            self.assertIn("queue is empty", buf.getvalue())
            self.assertIn("4000", buf.getvalue())
        finally:
            del os.environ["GPU_TURN_FAKE_FREE_MIB"]


if __name__ == "__main__":
    unittest.main()
