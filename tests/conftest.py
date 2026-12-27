"""Shared test fixtures: FakeGpuBackend and live ephemeral-port v2 HTTP+SSE server."""

from __future__ import annotations

import io
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from easycolab.server.http_server import create_http_server
from easycolab.server.jobs import TaskCancelledError
from easycolab.server.service import StudioService, TaskExecutionResult


class FakeGpuBackend:
    """Fast deterministic backend exercising the exact InferenceBackend seam without torch."""

    def __init__(self, *, step_delay: float = 0.01) -> None:
        self.step_delay = step_delay
        self.loaded_model = ""
        self.unload_calls = 0
        self.last_params: Dict[str, Any] = {}

    def gpu_info(self) -> Dict[str, Any]:
        return {
            "gpu": "NVIDIA Fake-A100 80GB",
            "gpu_count": 1,
            "rocm": False,
            "vram_used_gb": 1.25 if self.loaded_model else 0.0,
            "vram_total_gb": 80.0,
        }

    def current_model_key(self) -> str:
        return self.loaded_model

    def system_status_md(self, *, idle_minutes: int, output_dir: str) -> str:
        return f"**GPU**: `NVIDIA Fake-A100 80GB` | model=`{self.loaded_model or 'idle'}` | idle=`{idle_minutes}m`"

    def unload_vram(self) -> str:
        prev = self.loaded_model
        self.loaded_model = ""
        self.unload_calls += 1
        return f"已释放模型 `{prev}`" if prev else "显存已空闲"

    def generate_image(
        self,
        params: Dict[str, Any],
        output_dir: str,
        progress_cb: Callable[..., None],
        cancel_event: threading.Event,
    ) -> TaskExecutionResult:
        self.last_params = dict(params)
        spec = params["model_spec"]
        self.loaded_model = spec.server_key
        steps = max(1, int(params["steps"]))
        for i in range(1, steps + 1):
            if cancel_event.is_set():
                raise TaskCancelledError("fake image cancelled")
            pct = 20 + int((i / steps) * 75)
            progress_cb(phase="sampling", step=i, total_steps=steps, percent=pct, detail=f"采样 {i}/{steps}")
            if self.step_delay > 0:
                time.sleep(self.step_delay)
        out_path = os.path.join(output_dir, f"{spec.server_key}_fake.png")
        img = Image.new("RGB", (64, 64), color=(30, 144, 255))
        img.save(out_path, format="PNG")
        return TaskExecutionResult(output_path=out_path, seed=int(params["seed"]), log="✅ Fake image generated")

    def generate_video(
        self,
        params: Dict[str, Any],
        output_dir: str,
        progress_cb: Callable[..., None],
        cancel_event: threading.Event,
    ) -> TaskExecutionResult:
        self.last_params = dict(params)
        spec = params["model_spec"]
        self.loaded_model = spec.server_key
        if cancel_event.is_set():
            raise TaskCancelledError("fake video cancelled")
        progress_cb(phase="sampling", step=1, total_steps=1, percent=80, detail="Fake video rendering")
        out_path = os.path.join(output_dir, f"{spec.server_key}_fake.mp4")
        Path(out_path).write_bytes(b"\x00\x00\x00\x18ftypmp42fake_video_bytes")
        return TaskExecutionResult(output_path=out_path, seed=int(params["seed"]), log="✅ Fake video generated")

    def generate_audio(
        self,
        engine: str,
        params: Dict[str, Any],
        output_dir: str,
        progress_cb: Callable[..., None],
        cancel_event: threading.Event,
    ) -> TaskExecutionResult:
        self.last_params = {"engine": engine, **params}
        if cancel_event.is_set():
            raise TaskCancelledError("fake audio cancelled")
        ext = "mp3" if engine == "edge" else "wav"
        out_path = os.path.join(output_dir, f"{engine}_fake.{ext}")
        Path(out_path).write_bytes(b"ID3fake_audio_payload")
        return TaskExecutionResult(output_path=out_path, log=f"✅ Fake {engine} generated")

    def mux_av(
        self,
        params: Dict[str, Any],
        output_dir: str,
        progress_cb: Callable[..., None],
        cancel_event: threading.Event,
    ) -> TaskExecutionResult:
        self.last_params = dict(params)
        if cancel_event.is_set():
            raise TaskCancelledError("fake mux cancelled")
        out_path = os.path.join(output_dir, "final_av_fake.mp4")
        Path(out_path).write_bytes(b"\x00\x00\x00\x18ftypmp42fake_mux_bytes")
        return TaskExecutionResult(output_path=out_path, log="✅ Fake mux done")


@pytest.fixture()
def live_v2_server(tmp_path: Path):
    backend = FakeGpuBackend(step_delay=0.01)
    service = StudioService(
        backend,
        base_dir=str(tmp_path / "cloud_data"),
        idle_minutes=30,
        start_watchdog=False,
    )
    httpd = create_http_server(service, host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", service, backend
    finally:
        httpd.shutdown()
        httpd.server_close()
        service.close()
        thread.join(timeout=2.0)
