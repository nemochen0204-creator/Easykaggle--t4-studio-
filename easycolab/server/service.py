"""Framework-agnostic StudioService core with injectable InferenceBackend seam."""

from __future__ import annotations

import glob
import os
import re
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

from easycolab import PROTOCOL_VERSION, __version__
from easycolab.core.registry import (
    AUDIO_ENGINES,
    EDGE_VOICES,
    IMAGE_MODEL_LIST,
    IMAGE_RATIOS,
    VIDEO_MODEL_LIST,
    VIDEO_RESOLUTIONS,
    resolve_image_model,
    resolve_ratio,
    resolve_video_model,
    resolve_video_resolution,
)

from .jobs import AsyncJobManager, IdleWatchdog, TaskCancelledError, TaskRecord


@dataclass
class TaskExecutionResult:
    output_path: str
    log: str
    seed: Optional[int] = None
    extra: Dict[str, Any] = field(default_factory=dict)


class InferenceBackend(Protocol):
    """Seam between StudioService protocol/queue layer and GPU/ML execution."""

    def gpu_info(self) -> Dict[str, Any]: ...
    def current_model_key(self) -> str: ...
    def system_status_md(self, *, idle_minutes: int, output_dir: str) -> str: ...
    def unload_vram(self) -> str: ...
    def generate_image(
        self,
        params: Dict[str, Any],
        output_dir: str,
        progress_cb: Callable[..., None],
        cancel_event: threading.Event,
    ) -> TaskExecutionResult: ...
    def generate_video(
        self,
        params: Dict[str, Any],
        output_dir: str,
        progress_cb: Callable[..., None],
        cancel_event: threading.Event,
    ) -> TaskExecutionResult: ...
    def generate_audio(
        self,
        engine: str,
        params: Dict[str, Any],
        output_dir: str,
        progress_cb: Callable[..., None],
        cancel_event: threading.Event,
    ) -> TaskExecutionResult: ...
    def mux_av(
        self,
        params: Dict[str, Any],
        output_dir: str,
        progress_cb: Callable[..., None],
        cancel_event: threading.Event,
    ) -> TaskExecutionResult: ...


def _safe_filename(name: str, default_ext: str = ".bin") -> str:
    base = os.path.basename(str(name or "").replace("\\", "/"))
    clean = re.sub(r"[^a-zA-Z0-9._-]+", "_", base).strip("._")
    if not clean:
        clean = f"upload{default_ext}"
    if "." not in clean and default_ext:
        clean += default_ext
    return clean[:120]


class StudioService:
    """Deep server module serving HTTP/SSE v2, FastAPI mount, and optional Gradio UI."""

    def __init__(
        self,
        backend: InferenceBackend,
        *,
        base_dir: str,
        log_file: Optional[str] = None,
        idle_minutes: int = 30,
        shutdown_cb: Optional[Callable[[], None]] = None,
        start_watchdog: bool = True,
    ) -> None:
        self.backend = backend
        self.base_dir = os.path.abspath(base_dir)
        self.output_dir = os.path.join(self.base_dir, "outputs")
        self.img_dir = os.path.join(self.output_dir, "images")
        self.vid_dir = os.path.join(self.output_dir, "videos")
        self.aud_dir = os.path.join(self.output_dir, "audio")
        self.mux_dir = os.path.join(self.output_dir, "muxed")
        self.upload_dir = os.path.join(self.base_dir, "uploads")
        for d in (self.output_dir, self.img_dir, self.vid_dir, self.aud_dir, self.mux_dir, self.upload_dir):
            os.makedirs(d, exist_ok=True)

        self.log_file = log_file or os.path.join(self.base_dir, "app.log")
        os.makedirs(os.path.dirname(os.path.abspath(self.log_file)), exist_ok=True)
        self._log_lock = threading.Lock()
        self._start_ts = time.time()
        self._shutdown_cb = shutdown_cb

        self.jobs = AsyncJobManager(
            self._execute_task,
            on_activity=self._on_job_activity,
        )
        self.watchdog = IdleWatchdog(
            timeout_minutes=idle_minutes,
            is_busy=lambda: self.jobs.active_count() > 0,
            on_timeout=self._on_idle_timeout,
        )
        if start_watchdog:
            self.watchdog.start()

    def _on_job_activity(self) -> None:
        if hasattr(self, "watchdog"):
            self.watchdog.touch()

    def _on_idle_timeout(self) -> None:
        self.log_line(f"⏰ 云端独立看门狗触发：已连续闲置 {self.watchdog.timeout_minutes} 分钟，自动释放算力！")
        self.shutdown()

    def log_line(self, msg: str) -> None:
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n"
        with self._log_lock:
            try:
                with open(self.log_file, "a", encoding="utf-8") as f:
                    f.write(line)
            except Exception:
                pass

    def recent_logs(self, lines: int = 120) -> str:
        n = max(1, min(2000, int(lines)))
        try:
            with open(self.log_file, "r", encoding="utf-8", errors="replace") as f:
                content = f.readlines()
        except Exception as e:
            return f"(无法读取远端日志: {e})"
        tail = content[-n:]
        return "".join(tail) if tail else "(远端日志为空)"

    def status_markdown(self) -> str:
        return self.backend.system_status_md(
            idle_minutes=self.watchdog.timeout_minutes,
            output_dir=self.output_dir,
        )

    def health(self) -> Dict[str, Any]:
        self.watchdog.touch()
        gpu = self.backend.gpu_info()
        return {
            "ok": True,
            "protocol": PROTOCOL_VERSION,
            "version": __version__,
            "gpu": gpu.get("gpu", "CPU"),
            "gpu_count": gpu.get("gpu_count", 0),
            "rocm": bool(gpu.get("rocm", False)),
            "vram_used_gb": gpu.get("vram_used_gb", 0.0),
            "vram_total_gb": gpu.get("vram_total_gb", 0.0),
            "current_model": self.backend.current_model_key() or "",
            "uptime_sec": round(time.time() - self._start_ts, 1),
            "queue_depth": self.jobs.queue_depth(),
            "active_task_id": self.jobs.active_task_id(),
            "idle_minutes": self.watchdog.timeout_minutes,
            "capabilities": ["image", "video", "audio", "mux_av", "upload", "async_tasks", "sse"],
            "progress": self.jobs.get_progress_snapshot(),
            "status_md": self.status_markdown(),
        }

    def models_catalog(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "protocol": PROTOCOL_VERSION,
            "image_models": [m.to_dict() for m in IMAGE_MODEL_LIST],
            "ratios": list(IMAGE_RATIOS.keys()),
            "video_models": [m.to_dict() for m in VIDEO_MODEL_LIST],
            "video_resolutions": list(VIDEO_RESOLUTIONS.keys()),
            "audio_engines": [e.to_dict() for e in AUDIO_ENGINES.values()],
            "edge_voices": list(EDGE_VOICES.keys()),
        }

    def unload_vram(self) -> Dict[str, Any]:
        self.watchdog.touch()
        msg = self.backend.unload_vram()
        self.log_line(f"🧹 {msg}")
        return {"ok": True, "message": msg, "status_md": self.status_markdown()}

    def set_idle_timeout(self, minutes: int) -> Dict[str, Any]:
        val = self.watchdog.set_timeout(minutes)
        if val == 0:
            msg = "⏸️ 已关闭云端独立闲置自动关机。"
        else:
            msg = f"⏱️ 云端独立闲置自动关机已设为 {val} 分钟（断网/关软件也生效）。"
        self.log_line(msg)
        return {"ok": True, "idle_minutes": val, "message": msg}

    def shutdown(self) -> Dict[str, Any]:
        self.log_line("🛑 收到远端关机释放请求，正在卸载显存并准备退出...")
        try:
            self.backend.unload_vram()
        except Exception:
            pass
        if self._shutdown_cb is not None:
            threading.Thread(target=self._shutdown_cb, daemon=True).start()
        return {
            "ok": True,
            "message": "🛑 已卸载全部显存并下发远端关机指令，云端服务将在 2 秒内自动停止释放算力。",
        }

    def save_upload(self, filename: str, data: bytes) -> Dict[str, Any]:
        self.watchdog.touch()
        if not data:
            raise ValueError("上传文件内容为空")
        safe = _safe_filename(filename)
        uid = f"{uuid.uuid4().hex[:10]}_{safe}"
        dst = os.path.join(self.upload_dir, uid)
        with open(dst, "wb") as f:
            f.write(data)
        return {
            "ok": True,
            "upload_id": uid,
            "filename": safe,
            "size_bytes": len(data),
        }

    def resolve_upload(self, upload_id_or_path: Optional[str]) -> Optional[str]:
        raw = str(upload_id_or_path or "").strip()
        if not raw:
            return None
        # Allow upload_id stored in upload_dir
        clean = os.path.basename(raw.replace("\\", "/"))
        cand = os.path.abspath(os.path.join(self.upload_dir, clean))
        root = os.path.abspath(self.upload_dir)
        try:
            if os.path.commonpath([root, cand]) == root and os.path.isfile(cand):
                return cand
        except ValueError:
            pass
        # Allow referencing an existing generated artifact relative path inside output_dir
        art = self.resolve_artifact_optional(raw)
        if art:
            return art
        # Allow local path if explicitly inside base_dir (for Gradio UI / direct local calls)
        abs_raw = os.path.abspath(raw)
        try:
            if os.path.commonpath([self.base_dir, abs_raw]) == self.base_dir and os.path.isfile(abs_raw):
                return abs_raw
        except ValueError:
            pass
        return None

    def resolve_artifact_optional(self, rel_path: str) -> Optional[str]:
        try:
            p = self.resolve_artifact(rel_path)
            return p if os.path.isfile(p) else None
        except PermissionError:
            return None

    def resolve_artifact(self, rel_path: str) -> str:
        raw = str(rel_path or "").strip()
        if not raw or "\x00" in raw:
            raise PermissionError("Forbidden path")
        norm_rel = raw.replace("\\", "/")
        if norm_rel.startswith("/") or re.match(r"^[a-zA-Z]:", norm_rel):
            raise PermissionError("Forbidden path")
        if ".." in norm_rel.split("/"):
            raise PermissionError("Forbidden path")
        out_root = os.path.abspath(self.output_dir)
        cand = os.path.abspath(os.path.join(out_root, norm_rel))
        try:
            if os.path.commonpath([out_root, cand]) != out_root:
                raise PermissionError("Forbidden path")
        except ValueError as e:
            raise PermissionError("Forbidden path") from e
        return cand

    def list_gallery(self) -> Tuple[List[str], List[str], str]:
        imgs = sorted(glob.glob(os.path.join(self.img_dir, "*.png")), key=os.path.getmtime, reverse=True)[:24]
        vids = sorted(
            glob.glob(os.path.join(self.vid_dir, "*.mp4")) + glob.glob(os.path.join(self.mux_dir, "*.mp4")),
            key=os.path.getmtime,
            reverse=True,
        )[:12]
        auds = sorted(
            glob.glob(os.path.join(self.aud_dir, "*.wav")) + glob.glob(os.path.join(self.aud_dir, "*.mp3")),
            key=os.path.getmtime,
            reverse=True,
        )[:12]
        summary = (
            f"📂 输出根目录：`{self.output_dir}`\n\n"
            f"- 图片：`{len(imgs)}` 张｜视频/成品：`{len(vids)}` 条｜音频：`{len(auds)}` 条\n"
        )
        if auds:
            summary += "\n**最近生成的音频文件：**\n" + "\n".join(f"- `{os.path.basename(a)}`" for a in auds[:6])
        return imgs, vids, summary

    # ------------------------------------------------------------------
    # Unified Task Submission & Execution
    # ------------------------------------------------------------------
    SUPPORTED_TASK_KINDS = ("image", "video", "edge_tts", "f5_tts", "gpt_sovits", "indextts2", "cosyvoice2", "mux_av")

    def submit_task(self, kind: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        k = (kind or "").strip().lower()
        if k not in self.SUPPORTED_TASK_KINDS:
            raise ValueError(f"不支持的任务类型: {kind}（可选：{', '.join(self.SUPPORTED_TASK_KINDS)}）")
        rec = self.jobs.submit(k, dict(payload or {}))
        return {"ok": True, "task_id": rec.task_id, "status": rec.status, "task": rec.to_dict()}

    def run_task_sync(self, kind: str, payload: Dict[str, Any], timeout: Optional[float] = None) -> TaskRecord:
        k = (kind or "").strip().lower()
        if k not in self.SUPPORTED_TASK_KINDS:
            raise ValueError(f"不支持的任务类型: {kind}")
        rec = self.jobs.submit(k, dict(payload or {}))
        self.jobs.wait_for(rec.task_id, timeout=timeout)
        return rec

    def _artifact_envelope(self, res: TaskExecutionResult, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        out_path = res.output_path
        if not out_path or not os.path.isfile(out_path):
            raise RuntimeError(res.log or "任务未产出有效文件")
        rel_name = os.path.relpath(out_path, self.output_dir).replace("\\", "/")
        out: Dict[str, Any] = {
            "ok": True,
            "path": out_path,
            "rel_path": rel_name,
            "artifact_url": f"/ec/artifact?path={rel_name}",
            "log": res.log,
            "status_md": self.status_markdown(),
        }
        if res.seed is not None:
            out["seed"] = res.seed
        if res.extra:
            out.update(res.extra)
        if extra:
            out.update(extra)
        return out

    def _execute_task(self, rec: TaskRecord, progress_cb: Callable[..., None]) -> Dict[str, Any]:
        t0 = time.time()
        kind = rec.kind
        p = dict(rec.params)
        if rec.cancel_event.is_set():
            raise TaskCancelledError("任务启动前已取消")

        try:
            if kind == "image":
                spec = resolve_image_model(p.get("model_label") or p.get("model"))
                ratio_label, (width, height) = resolve_ratio(p.get("ratio_label") or p.get("ratio"))
                prompt = str(p.get("prompt") or "").strip()
                if not prompt:
                    raise ValueError("画面提示词不能为空")
                norm = {
                    "model_spec": spec,
                    "model_label": spec.api_label,
                    "prompt": prompt,
                    "neg_prompt": str(p.get("neg_prompt") or ""),
                    "ratio_label": ratio_label,
                    "width": width,
                    "height": height,
                    "steps": max(1, int(p.get("steps") or spec.steps)),
                    "cfg_scale": float(p["cfg_scale"]) if p.get("cfg_scale") is not None else spec.cfg,
                    "seed": int(p.get("seed") or 42),
                    "randomize_seed": bool(p.get("randomize_seed", True)),
                }
                res = self.backend.generate_image(norm, self.img_dir, progress_cb, rec.cancel_event)
                return self._artifact_envelope(
                    res,
                    {
                        "model_id": spec.id,
                        "model_label": spec.api_label,
                        "elapsed_sec": round(time.time() - t0, 2),
                    },
                )

            if kind == "video":
                spec = resolve_video_model(p.get("model_label") or p.get("model"))
                res_label, (width, height) = resolve_video_resolution(p.get("res_label") or p.get("resolution"))
                prompt = str(p.get("prompt") or "").strip()
                if not prompt:
                    raise ValueError("视频提示词不能为空")
                init_path = self.resolve_upload(p.get("init_image_upload") or p.get("init_image_path"))
                if spec.mode == "i2v" and not init_path:
                    raise ValueError("图生视频 (I2V) 模式必须提供首帧图片")
                norm = {
                    "model_spec": spec,
                    "model_label": spec.api_label,
                    "prompt": prompt,
                    "neg_prompt": str(p.get("neg_prompt") or ""),
                    "init_image_path": init_path,
                    "res_label": res_label,
                    "width": width,
                    "height": height,
                    "num_frames": int(p.get("num_frames") or 33),
                    "steps": max(1, int(p.get("steps") or spec.steps)),
                    "cfg_scale": float(p["cfg_scale"]) if p.get("cfg_scale") is not None else spec.cfg,
                    "fps": int(p.get("fps") or spec.fps),
                    "seed": int(p.get("seed") or 42),
                    "randomize_seed": bool(p.get("randomize_seed", True)),
                }
                res = self.backend.generate_video(norm, self.vid_dir, progress_cb, rec.cancel_event)
                return self._artifact_envelope(
                    res,
                    {
                        "model_id": spec.id,
                        "model_label": spec.api_label,
                        "elapsed_sec": round(time.time() - t0, 2),
                    },
                )

            if kind in ("edge_tts", "f5_tts", "gpt_sovits", "indextts2", "cosyvoice2"):
                engine_map = {
                    "edge_tts": "edge",
                    "f5_tts": "f5",
                    "gpt_sovits": "gpt_sovits",
                    "indextts2": "indextts2",
                    "cosyvoice2": "cosyvoice2",
                }
                eng = engine_map[kind]
                norm = dict(p)
                if eng != "edge":
                    ref_resolved = self.resolve_upload(p.get("ref_audio_upload") or p.get("ref_audio_path"))
                    if not ref_resolved:
                        raise ValueError("声音克隆模式必须先上传 3~10 秒参考音频")
                    norm["ref_audio_path"] = ref_resolved
                res = self.backend.generate_audio(eng, norm, self.aud_dir, progress_cb, rec.cancel_event)
                return self._artifact_envelope(res, {"engine": eng, "elapsed_sec": round(time.time() - t0, 2)})

            if kind == "mux_av":
                vid_path = self.resolve_upload(p.get("video_upload") or p.get("video_path"))
                voice_path = self.resolve_upload(p.get("voice_upload") or p.get("voice_path"))
                bgm_path = self.resolve_upload(p.get("bgm_upload") or p.get("bgm_path"))
                if not vid_path:
                    raise ValueError("音视频合成缺少有效视频文件")
                if not voice_path and not bgm_path:
                    raise ValueError("请至少提供一条人声配音或背景音乐 BGM")
                norm = {
                    "video_path": vid_path,
                    "voice_path": voice_path,
                    "bgm_path": bgm_path,
                    "voice_vol": float(p.get("voice_vol") if p.get("voice_vol") is not None else 1.0),
                    "bgm_vol": float(p.get("bgm_vol") if p.get("bgm_vol") is not None else 0.25),
                    "loop_video_to_audio": bool(p.get("loop_video_to_audio", True)),
                }
                res = self.backend.mux_av(norm, self.mux_dir, progress_cb, rec.cancel_event)
                return self._artifact_envelope(res, {"elapsed_sec": round(time.time() - t0, 2)})

            raise ValueError(f"未知任务类型: {kind}")
        except TaskCancelledError:
            raise
        except Exception as e:
            tb = traceback.format_exc()
            if len(tb) > 2500:
                tb = "...(truncated)...\n" + tb[-2500:]
            self.log_line(f"=== task {rec.task_id} ({kind}) FAILED ===\n{type(e).__name__}: {e!r}\n{tb}")
            raise

    def close(self) -> None:
        self.watchdog.stop()
        self.jobs.close()
