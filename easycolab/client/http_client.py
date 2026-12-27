"""Unified EasyColabClient: protocol auto-negotiation, async tasks, uploads, SSE, and legacy fallback."""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
import urllib.parse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from easycolab.core.config import save_bytes_with_fallback
from easycolab.core.registry import resolve_image_model, resolve_ratio, resolve_video_model, resolve_video_resolution


class TaskCancelledClientError(RuntimeError):
    """Raised when a task is cancelled from the client side."""


@dataclass
class TaskResult:
    ok: bool
    protocol: str
    local_path: Optional[Path]
    log: str
    seed: Optional[int] = None
    elapsed_sec: float = 0.0
    task_id: str = ""
    raw: Optional[Dict[str, Any]] = None


def _build_session() -> requests.Session:
    sess = requests.Session()
    retry = Retry(
        total=2,
        backoff_factor=0.3,
        status_forcelist=(502, 503, 504),
        allowed_methods=frozenset(["GET", "HEAD"]),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=16)
    sess.mount("http://", adapter)
    sess.mount("https://", adapter)
    return sess


class EasyColabClient:
    """Single deep client speaking ec-http-v2 (with seamless fallback to v1 & legacy Gradio)."""

    def __init__(self, base_url: str, *, session: Optional[requests.Session] = None, timeout: float = 15.0) -> None:
        self.base_url = (base_url or "").strip().rstrip("/")
        if not (self.base_url.startswith("http://") or self.base_url.startswith("https://")):
            raise ValueError(f"无效的云端服务地址：{base_url!r}")
        self.session = session or _build_session()
        self.timeout = float(timeout)
        self.protocol: str = "unknown"
        self.health_cache: Dict[str, Any] = {}
        self._legacy_gradio: Any = None

    def close(self) -> None:
        try:
            self.session.close()
        except Exception:
            pass

    def _get_legacy_gradio(self) -> Any:
        if self._legacy_gradio is None:
            from gradio_client import Client

            self._legacy_gradio = Client(self.base_url, verbose=False)
        return self._legacy_gradio

    # ------------------------------------------------------------------
    # Connection & Control Plane
    # ------------------------------------------------------------------
    def connect(self) -> Dict[str, Any]:
        """Probe /ec/health first (v2/v1), falling back to legacy Gradio if unavailable."""
        try:
            r = self.session.get(f"{self.base_url}/ec/health", timeout=self.timeout)
            if r.status_code == 200:
                data = r.json()
                self.protocol = str(data.get("protocol") or "ec-http-v1")
                self.health_cache = data
                return data
            if r.status_code not in (404, 405):
                raise RuntimeError(f"云端 /ec/health 返回 HTTP {r.status_code}: {r.text[:300]}")
        except requests.RequestException as http_err:
            # Only attempt Gradio fallback if server might be legacy Gradio without /ec/health
            last_err = http_err
        else:
            last_err = None

        try:
            cli = self._get_legacy_gradio()
            st = cli.predict(api_name="/get_status")
            self.protocol = "gradio-legacy"
            self.health_cache = {"ok": True, "protocol": "gradio-legacy", "gpu": "Legacy", "status_md": str(st)}
            return self.health_cache
        except Exception as g_err:
            if last_err is not None:
                raise RuntimeError(f"连接云端失败：{last_err}") from last_err
            raise RuntimeError(f"连接云端失败：{g_err}") from g_err

    def health(self) -> Dict[str, Any]:
        if self.protocol == "gradio-legacy":
            return self.connect()
        r = self.session.get(f"{self.base_url}/ec/health", timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        self.protocol = str(data.get("protocol") or self.protocol)
        self.health_cache = data
        return data

    def progress(self) -> Dict[str, Any]:
        r = self.session.get(f"{self.base_url}/ec/progress", timeout=min(self.timeout, 10.0))
        r.raise_for_status()
        return r.json()

    def models(self) -> Dict[str, Any]:
        r = self.session.get(f"{self.base_url}/ec/models", timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def logs(self, lines: int = 120) -> str:
        if self.protocol != "gradio-legacy":
            try:
                r = self.session.get(f"{self.base_url}/ec/logs", params={"lines": int(lines)}, timeout=self.timeout)
                if r.status_code == 200:
                    return str(r.json().get("log") or "")
            except Exception:
                pass
        cli = self._get_legacy_gradio()
        return str(cli.predict(int(lines), api_name="/get_recent_log"))

    def unload_vram(self) -> Dict[str, Any]:
        if self.protocol != "gradio-legacy":
            try:
                r = self.session.post(f"{self.base_url}/ec/unload_vram", timeout=30.0)
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass
        cli = self._get_legacy_gradio()
        res = cli.predict(api_name="/unload_vram")
        msg = res[0] if isinstance(res, (list, tuple)) else res
        return {"ok": True, "message": str(msg)}

    def set_idle_timeout(self, minutes: int) -> Dict[str, Any]:
        if self.protocol == "ec-http-v2":
            r = self.session.post(f"{self.base_url}/ec/idle_timeout", json={"minutes": int(minutes)}, timeout=self.timeout)
            r.raise_for_status()
            return r.json()
        if self.protocol == "gradio-legacy" or self._legacy_gradio is not None:
            cli = self._get_legacy_gradio()
            msg = cli.predict(int(minutes), api_name="/set_idle_timeout")
            return {"ok": True, "idle_minutes": int(minutes), "message": str(msg)}
        try:
            r = self.session.post(f"{self.base_url}/ec/idle_timeout", json={"minutes": int(minutes)}, timeout=self.timeout)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        return {"ok": False, "message": "旧版服务端不支持 HTTP 闲置设置"}

    def shutdown(self) -> Dict[str, Any]:
        if self.protocol == "ec-http-v2":
            r = self.session.post(f"{self.base_url}/ec/shutdown", timeout=self.timeout)
            r.raise_for_status()
            return r.json()
        try:
            r = self.session.post(f"{self.base_url}/ec/shutdown", timeout=self.timeout)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        cli = self._get_legacy_gradio()
        return {"ok": True, "message": str(cli.predict(api_name="/shutdown_server"))}

    def list_tasks(self, limit: int = 25) -> Dict[str, Any]:
        r = self.session.get(f"{self.base_url}/ec/tasks", params={"limit": int(limit)}, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def get_task(self, task_id: str) -> Dict[str, Any]:
        r = self.session.get(f"{self.base_url}/ec/tasks/{urllib.parse.quote(task_id)}", timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def cancel_task(self, task_id: str) -> Dict[str, Any]:
        r = self.session.post(f"{self.base_url}/ec/tasks/{urllib.parse.quote(task_id)}/cancel", timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    # ------------------------------------------------------------------
    # Upload & Artifact Download
    # ------------------------------------------------------------------
    def upload_file(self, local_path: str) -> str:
        p = Path(local_path)
        if not p.is_file():
            raise FileNotFoundError(f"待上传文件不存在：{local_path}")
        data = p.read_bytes()
        headers = {
            "Content-Type": "application/octet-stream",
            "X-Filename": urllib.parse.quote(p.name),
        }
        r = self.session.post(f"{self.base_url}/ec/upload", data=data, headers=headers, timeout=300.0)
        r.raise_for_status()
        j = r.json()
        if not j.get("ok") or not j.get("upload_id"):
            raise RuntimeError(j.get("error") or "上传失败")
        return str(j["upload_id"])

    def download_artifact(
        self,
        artifact_url_or_path: Any,
        dest_dir: Path,
        fallback_dir: Path,
        prefix: str,
        default_ext: str,
        *,
        output_path: str = "",
    ) -> Optional[Path]:
        src = artifact_url_or_path
        if isinstance(src, dict):
            src = src.get("video") or src.get("path") or src.get("url")
        if isinstance(src, (list, tuple)) and src:
            src = src[0]
        if not isinstance(src, str) or not src:
            return None

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        if src.startswith("/ec/"):
            src = f"{self.base_url}{src}"

        if os.path.isfile(src):
            ext = Path(src).suffix or default_ext
            content = Path(src).read_bytes()
            return save_bytes_with_fallback(content, dest_dir, fallback_dir, f"{prefix}_{ts}{ext}", explicit_path=output_path)

        if src.startswith("http://") or src.startswith("https://"):
            clean_path = urllib.parse.urlsplit(src).path
            qs = urllib.parse.parse_qs(urllib.parse.urlsplit(src).query)
            hint_name = (qs.get("path") or [clean_path])[0]
            ext = Path(hint_name).suffix or default_ext
            r = self.session.get(src, timeout=300.0)
            r.raise_for_status()
            return save_bytes_with_fallback(r.content, dest_dir, fallback_dir, f"{prefix}_{ts}{ext}", explicit_path=output_path)
        return None

    # ------------------------------------------------------------------
    # Async Task Runner (Gateway-Timeout-Proof over HTTP + SSE)
    # ------------------------------------------------------------------
    def _run_v2_async_task(
        self,
        kind: str,
        params: Dict[str, Any],
        *,
        dest_dir: Path,
        fallback_dir: Path,
        prefix: str,
        default_ext: str,
        output_path: str = "",
        on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        timeout_sec: float = 3600.0,
    ) -> TaskResult:
        t0 = time.time()
        r = self.session.post(f"{self.base_url}/ec/tasks", json={"kind": kind, "params": params}, timeout=30.0)
        if r.status_code not in (200, 202):
            raise RuntimeError(f"提交任务失败 (HTTP {r.status_code}): {r.text[:400]}")
        submit_j = r.json()
        task_id = str(submit_j["task_id"])

        stop_sse = threading.Event()
        sse_holder: List[requests.Response] = []
        sse_thread: Optional[threading.Thread] = None
        if on_progress is not None:
            sse_thread = threading.Thread(
                target=self._consume_sse_loop,
                args=(stop_sse, on_progress, sse_holder),
                daemon=True,
            )
            sse_thread.start()

        cancel_sent = False
        deadline = time.time() + timeout_sec
        try:
            while time.time() < deadline:
                if cancel_event is not None and cancel_event.is_set() and not cancel_sent:
                    cancel_sent = True
                    try:
                        self.cancel_task(task_id)
                    except Exception:
                        pass

                tr = self.session.get(f"{self.base_url}/ec/tasks/{urllib.parse.quote(task_id)}", timeout=15.0)
                if tr.status_code == 200:
                    tdata = (tr.json() or {}).get("task") or {}
                    status = tdata.get("status")
                    prog = tdata.get("progress")
                    if on_progress is not None and isinstance(prog, dict) and prog:
                        on_progress(prog)
                    if status == "done":
                        res = tdata.get("result") or {}
                        saved = self.download_artifact(
                            res.get("artifact_url"),
                            dest_dir,
                            fallback_dir,
                            prefix,
                            default_ext,
                            output_path=output_path,
                        )
                        return TaskResult(
                            ok=True,
                            protocol="ec-http-v2",
                            local_path=saved,
                            log=str(res.get("log") or "✅ 任务完成"),
                            seed=res.get("seed"),
                            elapsed_sec=round(time.time() - t0, 2),
                            task_id=task_id,
                            raw=res,
                        )
                    if status == "cancelled":
                        raise TaskCancelledClientError(tdata.get("error") or "任务已取消")
                    if status == "failed":
                        raise RuntimeError(tdata.get("error") or "云端任务执行失败")
                time.sleep(0.35)
            raise TimeoutError(f"云端任务等待超时 ({timeout_sec:.0f}s)")
        finally:
            stop_sse.set()
            for active_resp in list(sse_holder):
                try:
                    active_resp.close()
                except Exception:
                    pass
            if sse_thread is not None:
                sse_thread.join(timeout=0.08)

    def _consume_sse_loop(
        self,
        stop_ev: threading.Event,
        on_progress: Callable[[Dict[str, Any]], None],
        holder: Optional[List[requests.Response]] = None,
    ) -> None:
        url = f"{self.base_url}/ec/events"
        while not stop_ev.is_set():
            resp: Optional[requests.Response] = None
            try:
                resp = self.session.get(url, stream=True, timeout=(5, 25))
                if holder is not None:
                    holder.append(resp)
                if resp.status_code != 200 or "text/event-stream" not in (resp.headers.get("content-type") or ""):
                    return
                for raw in resp.iter_lines(chunk_size=1, decode_unicode=True):
                    if stop_ev.is_set():
                        return
                    if not raw or not raw.startswith("data:"):
                        continue
                    try:
                        snap = json.loads(raw[5:].strip())
                        if isinstance(snap, dict) and ("percent" in snap or "phase" in snap):
                            on_progress(snap)
                    except Exception:
                        pass
            except Exception:
                if stop_ev.wait(0.8):
                    return
            finally:
                if resp is not None:
                    if holder is not None and resp in holder:
                        holder.remove(resp)
                    try:
                        resp.close()
                    except Exception:
                        pass

    # ------------------------------------------------------------------
    # High-Level Generation Methods
    # ------------------------------------------------------------------
    def _is_v2(self) -> bool:
        if self.protocol == "unknown":
            try:
                self.connect()
            except Exception:
                pass
        return self.protocol == "ec-http-v2"

    def generate_image(
        self,
        *,
        prompt: str,
        model: str = "flux2_klein",
        ratio: str = "1:1",
        neg_prompt: str = "",
        steps: Optional[int] = None,
        cfg_scale: Optional[float] = None,
        seed: int = 42,
        randomize_seed: bool = True,
        dest_dir: Path,
        fallback_dir: Path,
        output_path: str = "",
        on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> TaskResult:
        spec = resolve_image_model(model)
        ratio_label, _ = resolve_ratio(ratio)
        payload = {
            "model_label": spec.api_label,
            "prompt": prompt.strip(),
            "neg_prompt": neg_prompt,
            "ratio_label": ratio_label,
            "steps": int(steps if steps is not None else spec.steps),
            "cfg_scale": float(cfg_scale if cfg_scale is not None else spec.cfg),
            "seed": int(seed),
            "randomize_seed": bool(randomize_seed),
        }
        if self._is_v2():
            return self._run_v2_async_task(
                "image",
                payload,
                dest_dir=dest_dir,
                fallback_dir=fallback_dir,
                prefix=f"img_{spec.id}",
                default_ext=".png",
                output_path=output_path,
                on_progress=on_progress,
                cancel_event=cancel_event,
            )

        t0 = time.time()
        # Try ec-http-v1 synchronous endpoint
        if self.protocol != "gradio-legacy":
            resp = self.session.post(f"{self.base_url}/ec/generate_image", json=payload, timeout=1800)
            if resp.status_code == 200:
                j = resp.json()
                if j.get("ok") and j.get("artifact_url"):
                    saved = self.download_artifact(j["artifact_url"], dest_dir, fallback_dir, f"img_{spec.id}", ".png", output_path=output_path)
                    return TaskResult(True, "ec-http-v1", saved, j.get("log") or "✅ 生图完成", j.get("seed"), round(time.time() - t0, 2), raw=j)
                raise RuntimeError(j.get("error") or "生图返回异常")
            if resp.status_code not in (404, 405):
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:400]}")

        # Fallback: legacy Gradio
        cli = self._get_legacy_gradio()
        out_img, log_txt, used_seed, _ = cli.predict(
            payload["model_label"],
            payload["prompt"],
            payload["neg_prompt"],
            payload["ratio_label"],
            payload["steps"],
            payload["cfg_scale"],
            payload["seed"],
            payload["randomize_seed"],
            api_name="/generate_image",
        )
        saved = self.download_artifact(out_img, dest_dir, fallback_dir, f"img_{spec.id}", ".png", output_path=output_path)
        return TaskResult(True, "gradio-legacy", saved, str(log_txt), used_seed, round(time.time() - t0, 2))

    def generate_video(
        self,
        *,
        prompt: str,
        model: str = "wan21",
        resolution: str = "640 × 384 (16:9 省显存快速 · T4 推荐)",
        neg_prompt: str = "",
        init_image_path: str = "",
        num_frames: int = 33,
        steps: Optional[int] = None,
        cfg_scale: Optional[float] = None,
        fps: Optional[int] = None,
        seed: int = 42,
        randomize_seed: bool = True,
        dest_dir: Path,
        fallback_dir: Path,
        output_path: str = "",
        on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> TaskResult:
        spec = resolve_video_model(model)
        res_label, _ = resolve_video_resolution(resolution)
        payload: Dict[str, Any] = {
            "model_label": spec.api_label,
            "prompt": prompt.strip(),
            "neg_prompt": neg_prompt,
            "res_label": res_label,
            "num_frames": int(num_frames),
            "steps": int(steps if steps is not None else spec.steps),
            "cfg_scale": float(cfg_scale if cfg_scale is not None else spec.cfg),
            "fps": int(fps if fps is not None else spec.fps),
            "seed": int(seed),
            "randomize_seed": bool(randomize_seed),
        }
        if self._is_v2():
            if spec.mode == "i2v" and init_image_path and os.path.isfile(init_image_path):
                payload["init_image_upload"] = self.upload_file(init_image_path)
            return self._run_v2_async_task(
                "video",
                payload,
                dest_dir=dest_dir,
                fallback_dir=fallback_dir,
                prefix=f"vid_{spec.id}",
                default_ext=".mp4",
                output_path=output_path,
                on_progress=on_progress,
                cancel_event=cancel_event,
            )

        from gradio_client import handle_file

        t0 = time.time()
        init_arg = handle_file(init_image_path) if (spec.mode == "i2v" and init_image_path and os.path.isfile(init_image_path)) else None
        cli = self._get_legacy_gradio()
        out_vid, log_txt, used_seed, _ = cli.predict(
            payload["model_label"],
            payload["prompt"],
            payload["neg_prompt"],
            init_arg,
            payload["res_label"],
            payload["num_frames"],
            payload["steps"],
            payload["cfg_scale"],
            payload["fps"],
            payload["seed"],
            payload["randomize_seed"],
            api_name="/generate_video",
        )
        saved = self.download_artifact(out_vid, dest_dir, fallback_dir, f"vid_{spec.id}", ".mp4", output_path=output_path)
        return TaskResult(True, "gradio-legacy", saved, str(log_txt), used_seed, round(time.time() - t0, 2))

    def generate_audio(
        self,
        *,
        engine: str,
        params: Dict[str, Any],
        dest_dir: Path,
        fallback_dir: Path,
        output_path: str = "",
        on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> TaskResult:
        eng = engine.strip().lower()
        kind_map = {
            "edge": ("edge_tts", ".mp3"),
            "f5": ("f5_tts", ".wav"),
            "gpt_sovits": ("gpt_sovits", ".wav"),
            "indextts2": ("indextts2", ".wav"),
            "cosyvoice2": ("cosyvoice2", ".wav"),
        }
        if eng not in kind_map:
            raise ValueError(f"不支持的语音引擎: {engine}")
        task_kind, ext = kind_map[eng]
        payload = dict(params)

        if self._is_v2():
            ref_local = str(payload.pop("ref_audio_path", "") or "").strip()
            if eng != "edge" and ref_local and os.path.isfile(ref_local):
                payload["ref_audio_upload"] = self.upload_file(ref_local)
            return self._run_v2_async_task(
                task_kind,
                payload,
                dest_dir=dest_dir,
                fallback_dir=fallback_dir,
                prefix=eng,
                default_ext=ext,
                output_path=output_path,
                on_progress=on_progress,
                cancel_event=cancel_event,
            )

        from gradio_client import handle_file

        t0 = time.time()
        cli = self._get_legacy_gradio()
        if eng == "edge":
            out_a, log_txt, _ = cli.predict(
                payload.get("text", ""), payload.get("voice", ""), int(payload.get("rate_pct", 0)), int(payload.get("pitch_hz", 0)),
                api_name="/generate_edge_tts",
            )
        elif eng == "f5":
            out_a, log_txt, _, _ = cli.predict(
                handle_file(payload["ref_audio_path"]), payload.get("ref_text", ""), payload.get("gen_text", ""),
                float(payload.get("speed", 1.0)), bool(payload.get("remove_silence", False)),
                int(payload.get("seed", 42)), bool(payload.get("randomize_seed", True)),
                api_name="/generate_f5_tts",
            )
        elif eng == "gpt_sovits":
            out_a, log_txt, _ = cli.predict(
                handle_file(payload["ref_audio_path"]), payload.get("prompt_text", ""), payload.get("prompt_lang", "zh"),
                payload.get("gen_text", ""), payload.get("text_lang", "zh"), float(payload.get("speed_factor", 1.0)),
                api_name="/generate_gpt_sovits",
            )
        elif eng == "indextts2":
            out_a, log_txt, _ = cli.predict(
                handle_file(payload["ref_audio_path"]), payload.get("gen_text", ""), payload.get("emo_text", ""),
                api_name="/generate_indextts2",
            )
        else:
            out_a, log_txt, _ = cli.predict(
                handle_file(payload["ref_audio_path"]), payload.get("prompt_text", ""), payload.get("gen_text", ""),
                payload.get("instruct_text", ""), float(payload.get("speed", 1.0)),
                api_name="/generate_cosyvoice2",
            )
        saved = self.download_artifact(out_a, dest_dir, fallback_dir, eng, ext, output_path=output_path)
        return TaskResult(True, "gradio-legacy", saved, str(log_txt), elapsed_sec=round(time.time() - t0, 2))

    def mux_av(
        self,
        *,
        video_path: str,
        voice_path: str = "",
        bgm_path: str = "",
        voice_vol: float = 1.0,
        bgm_vol: float = 0.25,
        loop_video_to_audio: bool = True,
        dest_dir: Path,
        fallback_dir: Path,
        output_path: str = "",
        on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> TaskResult:
        if self._is_v2():
            payload: Dict[str, Any] = {
                "video_upload": self.upload_file(video_path),
                "voice_vol": float(voice_vol),
                "bgm_vol": float(bgm_vol),
                "loop_video_to_audio": bool(loop_video_to_audio),
            }
            if voice_path and os.path.isfile(voice_path):
                payload["voice_upload"] = self.upload_file(voice_path)
            if bgm_path and os.path.isfile(bgm_path):
                payload["bgm_upload"] = self.upload_file(bgm_path)
            return self._run_v2_async_task(
                "mux_av",
                payload,
                dest_dir=dest_dir,
                fallback_dir=fallback_dir,
                prefix="final_av",
                default_ext=".mp4",
                output_path=output_path,
                on_progress=on_progress,
                cancel_event=cancel_event,
            )

        from gradio_client import handle_file

        t0 = time.time()
        cli = self._get_legacy_gradio()
        out_m, log_txt = cli.predict(
            handle_file(video_path),
            handle_file(voice_path) if (voice_path and os.path.isfile(voice_path)) else None,
            handle_file(bgm_path) if (bgm_path and os.path.isfile(bgm_path)) else None,
            float(voice_vol),
            float(bgm_vol),
            bool(loop_video_to_audio),
            api_name="/mux_video_audio",
        )
        saved = self.download_artifact(out_m, dest_dir, fallback_dir, "final_av", ".mp4", output_path=output_path)
        return TaskResult(True, "gradio-legacy", saved, str(log_txt), elapsed_sec=round(time.time() - t0, 2))
