"""Thread-safe pub/sub EventBus, async single-GPU task queue, and idle watchdog."""

from __future__ import annotations

import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple


class TaskCancelledError(RuntimeError):
    """Raised when a queued or running task is cancelled by the user."""


@dataclass
class TaskRecord:
    task_id: str
    kind: str
    params: Dict[str, Any]
    status: str = "queued"  # queued | running | done | failed | cancelled
    created_at: float = field(default_factory=time.time)
    started_at: float = 0.0
    finished_at: float = 0.0
    progress: Dict[str, Any] = field(default_factory=dict)
    result: Optional[Dict[str, Any]] = None
    error: str = ""
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)
    done_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        elapsed = 0.0
        if self.started_at > 0:
            end_ts = self.finished_at if self.finished_at > 0 else time.time()
            elapsed = round(max(0.0, end_ts - self.started_at), 2)
        return {
            "task_id": self.task_id,
            "kind": self.kind,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_sec": elapsed,
            "progress": dict(self.progress),
            "result": self.result,
            "error": self.error,
        }


class EventBus:
    """Condition-based event broadcast so SSE streams wake in <1ms without busy polling."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._seq: int = 0
        self._closed: bool = False
        self._last_event: Tuple[str, Dict[str, Any]] = ("progress", {})

    def publish(self, event_name: str, payload: Dict[str, Any]) -> int:
        with self._cond:
            self._seq += 1
            self._last_event = (event_name, dict(payload))
            self._cond.notify_all()
            return self._seq

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def subscribe(
        self,
        initial_fn: Callable[[], Dict[str, Any]],
        *,
        heartbeat_sec: float = 10.0,
        stop_event: Optional[threading.Event] = None,
    ) -> Iterator[Tuple[str, Dict[str, Any]]]:
        yield ("progress", initial_fn())
        with self._cond:
            last_seq = self._seq
        while True:
            if stop_event is not None and stop_event.is_set():
                return
            with self._cond:
                if self._closed:
                    return
                if self._seq == last_seq:
                    self._cond.wait(timeout=heartbeat_sec)
                if self._closed or (stop_event is not None and stop_event.is_set()):
                    return
                if self._seq != last_seq:
                    last_seq = self._seq
                    ev_name, data = self._last_event
                    yield (ev_name, dict(data))
                    continue
            # Heartbeat keeps reverse proxies / Cloudflare tunnels open cleanly.
            yield ("progress", initial_fn())


class AsyncJobManager:
    """Serializes GPU workloads on a dedicated worker thread with live progress & cancel."""

    def __init__(
        self,
        executor: Callable[[TaskRecord, Callable[..., None]], Dict[str, Any]],
        *,
        max_history: int = 50,
        on_activity: Optional[Callable[[], None]] = None,
    ) -> None:
        self._executor = executor
        self._max_history = max(5, int(max_history))
        self._on_activity = on_activity
        self._lock = threading.Lock()
        self._tasks: Dict[str, TaskRecord] = {}
        self._order: List[str] = []
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._active_task_id: str = ""
        self._closed = False
        self.events = EventBus()

        self._progress: Dict[str, Any] = {
            "active": False,
            "task_id": "",
            "phase": "idle",
            "model": "",
            "step": 0,
            "total_steps": 0,
            "percent": 0,
            "download_mb": 0.0,
            "detail": "空闲",
            "started_at": 0.0,
            "updated_at": time.time(),
        }

        self._worker = threading.Thread(target=self._run_loop, name="ec-gpu-worker", daemon=True)
        self._worker.start()

    def _touch(self) -> None:
        if self._on_activity is not None:
            try:
                self._on_activity()
            except Exception:
                pass

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for t in self._tasks.values() if t.status in ("queued", "running"))

    def queue_depth(self) -> int:
        with self._lock:
            return sum(1 for t in self._tasks.values() if t.status == "queued")

    def active_task_id(self) -> str:
        with self._lock:
            return self._active_task_id

    def get_progress_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            snap = dict(self._progress)
        if snap.get("active") and snap.get("started_at"):
            snap["elapsed_sec"] = round(max(0.0, time.time() - float(snap["started_at"])), 1)
        else:
            snap["elapsed_sec"] = 0.0
        return snap

    def update_progress(
        self,
        *,
        active: Optional[bool] = None,
        task_id: Optional[str] = None,
        phase: Optional[str] = None,
        model: Optional[str] = None,
        step: Optional[int] = None,
        total_steps: Optional[int] = None,
        percent: Optional[int] = None,
        download_mb: Optional[float] = None,
        detail: Optional[str] = None,
        started_at: Optional[float] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if active is not None:
                self._progress["active"] = bool(active)
            if task_id is not None:
                self._progress["task_id"] = str(task_id)
            if phase is not None:
                self._progress["phase"] = str(phase)
            if model is not None:
                self._progress["model"] = str(model)
            if step is not None:
                self._progress["step"] = int(step)
            if total_steps is not None:
                self._progress["total_steps"] = int(total_steps)
            if percent is not None:
                self._progress["percent"] = max(0, min(100, int(percent)))
            if download_mb is not None:
                self._progress["download_mb"] = round(float(download_mb), 1)
            if detail is not None:
                self._progress["detail"] = str(detail)
            if started_at is not None:
                self._progress["started_at"] = float(started_at)
            self._progress["updated_at"] = time.time()
            snap = dict(self._progress)
            cur_id = snap.get("task_id") or self._active_task_id
            rec = self._tasks.get(cur_id)
            if rec is not None:
                rec.progress = dict(snap)
        if snap.get("active") and snap.get("started_at"):
            snap["elapsed_sec"] = round(max(0.0, time.time() - float(snap["started_at"])), 1)
        else:
            snap["elapsed_sec"] = 0.0
        self.events.publish("progress", snap)
        return snap

    def submit(self, kind: str, params: Dict[str, Any]) -> TaskRecord:
        self._touch()
        task_id = f"ec_{uuid.uuid4().hex[:12]}"
        rec = TaskRecord(task_id=task_id, kind=kind, params=dict(params))
        with self._lock:
            self._tasks[task_id] = rec
            self._order.append(task_id)
            self._trim_history_unlocked()
        self._queue.put(task_id)
        self.events.publish("task", rec.to_dict())
        return rec

    def _trim_history_unlocked(self) -> None:
        while len(self._order) > self._max_history:
            oldest = self._order[0]
            rec = self._tasks.get(oldest)
            if rec is not None and rec.status in ("queued", "running"):
                break
            self._order.pop(0)
            self._tasks.pop(oldest, None)

    def get_task(self, task_id: str) -> Optional[TaskRecord]:
        with self._lock:
            return self._tasks.get(task_id)

    def list_tasks(self, limit: int = 25) -> List[Dict[str, Any]]:
        with self._lock:
            ids = list(reversed(self._order[-max(1, int(limit)) :]))
            return [self._tasks[i].to_dict() for i in ids if i in self._tasks]

    def cancel(self, task_id: str) -> Tuple[bool, str]:
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec is None:
                return False, "任务不存在"
            if rec.status in ("done", "failed", "cancelled"):
                return False, f"任务已处于终态 ({rec.status})"
            rec.cancel_event.set()
            if rec.status == "queued":
                rec.status = "cancelled"
                rec.finished_at = time.time()
                rec.error = "用户取消了排队任务"
                rec.done_event.set()
                snap = rec.to_dict()
            else:
                snap = None
        if snap is not None:
            self.events.publish("task", snap)
            return True, "已取消排队任务"
        return True, "已下发取消信号（当前步结束后立即中止）"

    def wait_for(self, task_id: str, timeout: Optional[float] = None) -> Optional[TaskRecord]:
        rec = self.get_task(task_id)
        if rec is None:
            return None
        rec.done_event.wait(timeout=timeout)
        return rec

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._queue.put(None)
        self.events.close()
        self._worker.join(timeout=2.0)

    def _run_loop(self) -> None:
        while True:
            task_id = self._queue.get()
            if task_id is None:
                return
            with self._lock:
                rec = self._tasks.get(task_id)
                if rec is None or rec.status == "cancelled" or rec.cancel_event.is_set():
                    if rec is not None and rec.status != "cancelled":
                        rec.status = "cancelled"
                        rec.finished_at = time.time()
                        rec.done_event.set()
                    continue
                rec.status = "running"
                rec.started_at = time.time()
                self._active_task_id = task_id

            self._touch()
            self.update_progress(
                active=True,
                task_id=task_id,
                phase="starting",
                model=str(rec.params.get("model_label") or rec.params.get("model") or rec.kind),
                step=0,
                total_steps=int(rec.params.get("steps") or 0),
                percent=3,
                download_mb=0.0,
                detail=f"开始执行任务 {rec.kind}...",
                started_at=rec.started_at,
            )

            def _progress_cb(**kw: Any) -> None:
                kw.setdefault("task_id", task_id)
                kw.setdefault("active", True)
                self.update_progress(**kw)

            try:
                result = self._executor(rec, _progress_cb)
                with self._lock:
                    if rec.cancel_event.is_set():
                        rec.status = "cancelled"
                        rec.error = "任务已取消"
                    else:
                        rec.status = "done"
                        rec.result = result
                    rec.finished_at = time.time()
                    self._active_task_id = ""
                    rec.done_event.set()
                    snap_task = rec.to_dict()
                self.update_progress(
                    active=False,
                    task_id=task_id,
                    phase="cancelled" if snap_task["status"] == "cancelled" else "done",
                    percent=100 if snap_task["status"] == "done" else self._progress.get("percent", 0),
                    detail=str((result or {}).get("summary") or (result or {}).get("log") or "任务完成")[:180],
                )
                self.events.publish("task", snap_task)
            except TaskCancelledError as ce:
                with self._lock:
                    rec.status = "cancelled"
                    rec.error = str(ce) or "任务已取消"
                    rec.finished_at = time.time()
                    self._active_task_id = ""
                    rec.done_event.set()
                    snap_task = rec.to_dict()
                self.update_progress(
                    active=False,
                    task_id=task_id,
                    phase="cancelled",
                    detail="任务已被用户取消",
                )
                self.events.publish("task", snap_task)
            except Exception as exc:
                err_msg = str(exc) or f"{type(exc).__name__}"
                with self._lock:
                    rec.status = "failed"
                    rec.error = err_msg
                    rec.finished_at = time.time()
                    self._active_task_id = ""
                    rec.done_event.set()
                    snap_task = rec.to_dict()
                self.update_progress(
                    active=False,
                    task_id=task_id,
                    phase="error",
                    detail=f"任务失败：{err_msg[:140]}",
                )
                self.events.publish("task", snap_task)
            finally:
                self._touch()


class IdleWatchdog:
    """Independent cloud-side idle shutdown timer that pauses while jobs are active."""

    def __init__(
        self,
        *,
        timeout_minutes: int,
        is_busy: Callable[[], bool],
        on_timeout: Callable[[], None],
        check_interval_sec: float = 15.0,
    ) -> None:
        self._lock = threading.Lock()
        self._timeout_min = max(0, int(timeout_minutes))
        self._last_activity = time.time()
        self._is_busy = is_busy
        self._on_timeout = on_timeout
        self._interval = max(0.05, float(check_interval_sec))
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def timeout_minutes(self) -> int:
        with self._lock:
            return self._timeout_min

    def touch(self) -> None:
        with self._lock:
            self._last_activity = time.time()

    def set_timeout(self, minutes: int) -> int:
        val = max(0, int(minutes))
        with self._lock:
            self._timeout_min = val
            self._last_activity = time.time()
        return val

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._last_activity = time.time()
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="ec-idle-watchdog", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=1.0)

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            if self._is_busy():
                self.touch()
                continue
            with self._lock:
                mins = self._timeout_min
                elapsed = time.time() - self._last_activity
            if mins > 0 and elapsed >= mins * 60:
                self._on_timeout()
                return
