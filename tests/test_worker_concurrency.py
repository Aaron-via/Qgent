import threading
import time

import qgent.worker as worker
from qgent.config import Settings


class FakeRepo:
    def __init__(self, count: int = 2) -> None:
        self._lock = threading.Lock()
        self.tasks = [
            {"task_id": f"t{index}", "kind": "ingest", "user_id": index}
            for index in range(count)
        ]
        self.failures: list[tuple[str, str]] = []

    def claim_next(self):
        with self._lock:
            return self.tasks.pop(0) if self.tasks else None

    def requeue_stale(self, max_age_minutes: int = 10) -> int:
        return 0

    def fail(self, task_id: str, error: str) -> None:
        self.failures.append((task_id, error))


def _settings(**overrides) -> Settings:
    values = {
        "worker_task_concurrency": 1,
        "worker_poll_seconds": 0.01,
        "rate_limit_backend": "memory",
    }
    values.update(overrides)
    return Settings(**values)


def test_two_tasks_overlap_when_concurrency_is_two(monkeypatch):
    repo = FakeRepo()
    monkeypatch.setattr(worker, "TaskRepo", lambda db: repo)
    barrier = threading.Barrier(2, timeout=5.0)
    seen: list[str] = []

    def fake_run_task(**kwargs):
        seen.append(kwargs["task"]["task_id"])
        # Both tasks must get here before either can finish; a serial worker
        # would time out on the barrier.
        barrier.wait()
        return True

    monkeypatch.setattr(worker, "run_task", fake_run_task)
    stop = threading.Event()
    thread = threading.Thread(
        target=worker.run_loop,
        args=(None, _settings(worker_task_concurrency=2), stop),
        daemon=True,
    )
    thread.start()
    try:
        deadline = time.monotonic() + 5.0
        while len(seen) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert sorted(seen) == ["t0", "t1"]
        assert repo.failures == []
    finally:
        stop.set()
        thread.join(timeout=5.0)
    assert not thread.is_alive()


def test_default_concurrency_keeps_tasks_serial(monkeypatch):
    repo = FakeRepo()
    monkeypatch.setattr(worker, "TaskRepo", lambda db: repo)
    lock = threading.Lock()
    active = 0
    peak = 0
    completed: list[str] = []
    done = threading.Event()

    def fake_run_task(**kwargs):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.05)
        with lock:
            active -= 1
            completed.append(kwargs["task"]["task_id"])
            if len(completed) == 2:
                done.set()
        return True

    monkeypatch.setattr(worker, "run_task", fake_run_task)
    stop = threading.Event()
    thread = threading.Thread(
        target=worker.run_loop,
        args=(None, _settings(worker_task_concurrency=1), stop),
        daemon=True,
    )
    thread.start()
    try:
        assert done.wait(5.0)
        assert peak == 1
        assert sorted(completed) == ["t0", "t1"]
    finally:
        stop.set()
        thread.join(timeout=5.0)
    assert not thread.is_alive()