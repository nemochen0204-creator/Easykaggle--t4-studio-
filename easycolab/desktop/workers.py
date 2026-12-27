"""Background Qt worker threads so the desktop UI never blocks."""

from __future__ import annotations

import subprocess
import threading
import traceback
from pathlib import Path
from typing import Any, Callable, List, Optional

from PySide6.QtCore import QThread, Signal

from easycolab.core.os_shell import SUBPROC_KWARGS, build_bridge_cmd


class SubprocessStreamWorker(QThread):
    log_line = Signal(str)
    open_url = Signal(str)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        args: List[str],
        *,
        app_dir: Path,
        is_frozen: bool = False,
        bridge: str = "colab",
    ) -> None:
        super().__init__()
        self.args = list(args)
        self.app_dir = app_dir
        self.is_frozen = is_frozen
        self.bridge = bridge if bridge in ("colab", "kaggle") else "colab"

    def run(self) -> None:
        try:
            proc = subprocess.Popen(
                build_bridge_cmd(self.bridge, self.args, self.app_dir, is_frozen=self.is_frozen, unbuffered=True),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                **SUBPROC_KWARGS,
            )
            found_url = ""
            err_msg = ""
            all_lines: List[str] = []
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.rstrip("\r\n")
                all_lines.append(line)
                if line.startswith("WAKE_URL:"):
                    found_url = line.split("WAKE_URL:", 1)[1].strip()
                elif line.startswith("WAKE_ERROR:"):
                    err_msg = line.split("WAKE_ERROR:", 1)[1].strip()
                elif line.startswith("OPEN_BROWSER:"):
                    self.open_url.emit(line.split("OPEN_BROWSER:", 1)[1].strip())
                    continue
                self.log_line.emit(line)
            rc = proc.wait()
            if err_msg:
                self.failed.emit(err_msg)
            elif found_url:
                self.finished_ok.emit(found_url)
            elif rc == 0:
                self.finished_ok.emit("\n".join(all_lines))
            else:
                self.failed.emit(f"进程退出码 {rc}")
        except Exception as e:
            self.failed.emit(str(e))


class CallableWorker(QThread):
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable[[], Any]) -> None:
        super().__init__()
        self.fn = fn

    def run(self) -> None:
        try:
            self.succeeded.emit(self.fn())
        except Exception as e:
            traceback.print_exc()
            self.failed.emit(str(e))


class TaskWorker(QThread):
    """Unified cancellable async task worker with real-time SSE progress signal."""

    progress_update = Signal(dict)
    succeeded = Signal(object)
    cancelled = Signal(str)
    failed = Signal(str)

    def __init__(self, fn: Callable[[Callable[[dict], None], threading.Event], Any]) -> None:
        super().__init__()
        self.fn = fn
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        from easycolab.client.http_client import TaskCancelledClientError

        try:
            res = self.fn(self._emit_progress, self.cancel_event)
            self.succeeded.emit(res)
        except TaskCancelledClientError as ce:
            self.cancelled.emit(str(ce))
        except Exception as e:
            traceback.print_exc()
            self.failed.emit(str(e))

    def _emit_progress(self, snap: dict) -> None:
        if isinstance(snap, dict):
            self.progress_update.emit(snap)
