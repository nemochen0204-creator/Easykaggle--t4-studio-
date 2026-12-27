"""Zero-dependency HTTP/SSE v2 server + optional FastAPI mount adapter."""

from __future__ import annotations

import asyncio
import json
import mimetypes
import os
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional, Tuple

from easycolab import PROTOCOL_VERSION, __version__

from .service import StudioService

MAX_JSON_BODY = 4 * 1024 * 1024
MAX_UPLOAD_BODY = 512 * 1024 * 1024

_DASHBOARD_HTML = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>EasyKaggle-T4 Studio · Cloud Engine v2</title>
<style>
body{background:#0f172a;color:#e2e8f0;font-family:system-ui,-apple-system,sans-serif;max-width:860px;margin:32px auto;padding:0 16px}
.card{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:18px;margin-bottom:16px}
h1{font-size:20px;margin:0 0 8px} .muted{color:#94a3b8;font-size:13px}
pre{background:#0b1120;border-radius:8px;padding:12px;overflow:auto;font-size:12px;max-height:280px}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;background:#065f46;color:#6ee7b7;font-size:12px;font-weight:600}
</style></head><body>
<div class="card"><h1>⚡ EasyKaggle-T4 Studio · Cloud Engine v2 <span class="badge" id="proto">online</span></h1>
<div class="muted">纯原生 HTTP + SSE 极速引擎（免 Gradio 队列超时）· 复制当前浏览器地址粘贴到桌面端即可连接</div></div>
<div class="card"><strong>GPU 与显存状态</strong><pre id="health">加载中...</pre></div>
<div class="card"><strong>实时任务进度 (SSE)</strong><pre id="prog">等待任务...</pre></div>
<script>
async function refresh(){
  try{
    const r = await fetch('/ec/health');
    const j = await r.json();
    document.getElementById('proto').textContent = j.protocol + ' · ' + j.gpu;
    document.getElementById('health').textContent = JSON.stringify({gpu:j.gpu,vram_used_gb:j.vram_used_gb,vram_total_gb:j.vram_total_gb,current_model:j.current_model,queue_depth:j.queue_depth,uptime_sec:j.uptime_sec}, null, 2);
  }catch(e){document.getElementById('health').textContent = String(e);}
}
refresh(); setInterval(refresh, 5000);
try{
  const es = new EventSource('/ec/events');
  es.addEventListener('progress', e => { document.getElementById('prog').textContent = JSON.stringify(JSON.parse(e.data), null, 2); });
}catch(e){}
</script></body></html>
"""


class EasyColabHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: Tuple[str, int], service: StudioService):
        self.service = service
        self.stop_event = threading.Event()
        super().__init__(server_address, _EasyColabRequestHandler)

    def shutdown(self) -> None:
        self.stop_event.set()
        self.service.jobs.events.close()
        super().shutdown()


class _EasyColabRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        # Silence per-request stderr spam; errors are persisted via StudioService.log_line.
        return

    @property
    def service(self) -> StudioService:
        return self.server.service  # type: ignore[attr-defined]

    def _send_json(self, data: Dict[str, Any], status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html: str, status: int = 200) -> None:
        body = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self, max_bytes: int = MAX_JSON_BODY) -> bytes:
        length = int(self.headers.get("Content-Length") or "0")
        if length < 0 or length > max_bytes:
            raise ValueError(f"请求体过大 ({length} > {max_bytes})")
        return self.rfile.read(length) if length > 0 else b""

    def _read_json(self) -> Dict[str, Any]:
        raw = self._read_body(MAX_JSON_BODY)
        if not raw:
            return {}
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body 必须为对象")
        return parsed

    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path.rstrip("/") or "/"
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/":
            self._send_html(_DASHBOARD_HTML)
            return

        if path == "/ec/health":
            self._send_json(self.service.health())
            return

        if path == "/ec/progress":
            self._send_json(self.service.jobs.get_progress_snapshot())
            return

        if path == "/ec/models":
            self._send_json(self.service.models_catalog())
            return

        if path == "/ec/logs":
            try:
                lines = int((qs.get("lines") or ["120"])[0])
            except Exception:
                lines = 120
            self._send_json({"ok": True, "log": self.service.recent_logs(lines)})
            return

        if path == "/ec/tasks":
            try:
                limit = int((qs.get("limit") or ["25"])[0])
            except Exception:
                limit = 25
            self._send_json({"ok": True, "tasks": self.service.jobs.list_tasks(limit)})
            return

        if path.startswith("/ec/tasks/"):
            task_id = path[len("/ec/tasks/") :].strip("/")
            rec = self.service.jobs.get_task(task_id)
            if rec is None:
                self._send_json({"ok": False, "error": "Task not found"}, status=404)
                return
            self._send_json({"ok": True, "task": rec.to_dict()})
            return

        if path == "/ec/events":
            self._stream_sse()
            return

        if path == "/ec/artifact":
            rel = (qs.get("path") or [""])[0]
            try:
                full = self.service.resolve_artifact(rel)
            except PermissionError:
                self._send_json({"ok": False, "error": "Forbidden path"}, status=403)
                return
            if not os.path.isfile(full):
                self._send_json({"ok": False, "error": "Artifact not found"}, status=404)
                return
            ctype, _ = mimetypes.guess_type(full)
            size = os.path.getsize(full)
            fname = os.path.basename(full)
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Content-Length", str(size))
            self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
            self.end_headers()
            with open(full, "rb") as f:
                while True:
                    chunk = f.read(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
            return

        self._send_json({"ok": False, "error": f"Not found: {path}"}, status=404)

    def _stream_sse(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        stop_ev = getattr(self.server, "stop_event", None)
        try:
            # Flush proxy/client read buffers immediately on SSE handshake
            self.wfile.write((": ec-sse-open " + (" " * 1024) + "\n\n").encode("utf-8"))
            self.wfile.flush()
            for ev_name, payload in self.service.jobs.events.subscribe(
                self.service.jobs.get_progress_snapshot,
                heartbeat_sec=10.0,
                stop_event=stop_ev,
            ):
                frame = f"event: {ev_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(frame)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    def do_POST(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path.rstrip("/") or "/"
        qs = urllib.parse.parse_qs(parsed.query)

        try:
            if path == "/ec/unload_vram":
                self._send_json(self.service.unload_vram())
                return

            if path == "/ec/idle_timeout":
                body = self._read_json()
                mins = int(body.get("minutes", 30))
                self._send_json(self.service.set_idle_timeout(mins))
                return

            if path == "/ec/shutdown":
                self._send_json(self.service.shutdown())
                return

            if path == "/ec/upload":
                raw = self._read_body(MAX_UPLOAD_BODY)
                fname = (
                    self.headers.get("X-Filename")
                    or (qs.get("filename") or [""])[0]
                    or "upload.bin"
                )
                fname = urllib.parse.unquote(fname)
                res = self.service.save_upload(fname, raw)
                self._send_json(res, status=200)
                return

            if path == "/ec/tasks":
                body = self._read_json()
                kind = str(body.get("kind") or "")
                params = body.get("params") if isinstance(body.get("params"), dict) else body
                res = self.service.submit_task(kind, params)
                self._send_json(res, status=202)
                return

            if path.startswith("/ec/tasks/") and path.endswith("/cancel"):
                task_id = path[len("/ec/tasks/") : -len("/cancel")].strip("/")
                ok, msg = self.service.jobs.cancel(task_id)
                self._send_json({"ok": ok, "task_id": task_id, "message": msg}, status=200 if ok else 404)
                return

            if path == "/ec/generate_image":
                # Backward-compatible v1 synchronous endpoint routed through v2 queue
                body = self._read_json()
                rec = self.service.run_task_sync("image", body)
                if rec.status == "done" and rec.result:
                    out = dict(rec.result)
                    out["task_id"] = rec.task_id
                    self._send_json(out, status=200)
                else:
                    self._send_json(
                        {
                            "ok": False,
                            "task_id": rec.task_id,
                            "error": rec.error or "生图失败",
                            "status_md": self.service.status_markdown(),
                        },
                        status=500,
                    )
                return

            self._send_json({"ok": False, "error": f"Not found: {path}"}, status=404)
        except ValueError as ve:
            self._send_json({"ok": False, "error": str(ve)}, status=400)
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=500)


def create_http_server(service: StudioService, host: str = "0.0.0.0", port: int = 7860) -> EasyColabHTTPServer:
    return EasyColabHTTPServer((host, int(port)), service)


def mount_onto_fastapi(app: Any, service: StudioService) -> None:
    """Mount the exact same StudioService v2 endpoints onto an existing FastAPI/Gradio app."""
    if app is None or getattr(app, "_ec_v2_mounted", False):
        return
    from fastapi import Body, HTTPException, Request
    from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

    @app.get("/ec/health")
    def ec_health():
        return JSONResponse(service.health())

    @app.get("/ec/progress")
    def ec_progress():
        return JSONResponse(service.jobs.get_progress_snapshot())

    @app.get("/ec/models")
    def ec_models():
        return JSONResponse(service.models_catalog())

    @app.get("/ec/logs")
    def ec_logs(lines: int = 120):
        return JSONResponse({"ok": True, "log": service.recent_logs(lines)})

    @app.get("/ec/tasks")
    def ec_list_tasks(limit: int = 25):
        return JSONResponse({"ok": True, "tasks": service.jobs.list_tasks(limit)})

    @app.get("/ec/tasks/{task_id}")
    def ec_get_task(task_id: str):
        rec = service.jobs.get_task(task_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Task not found")
        return JSONResponse({"ok": True, "task": rec.to_dict()})

    @app.post("/ec/tasks")
    def ec_submit_task(payload: Dict[str, Any] = Body(...)):
        try:
            kind = str(payload.get("kind") or "")
            params = payload.get("params") if isinstance(payload.get("params"), dict) else payload
            return JSONResponse(service.submit_task(kind, params), status_code=202)
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve))

    @app.post("/ec/tasks/{task_id}/cancel")
    def ec_cancel_task(task_id: str):
        ok, msg = service.jobs.cancel(task_id)
        return JSONResponse({"ok": ok, "task_id": task_id, "message": msg}, status_code=200 if ok else 404)

    @app.post("/ec/upload")
    async def ec_upload(request: Request, filename: str = "upload.bin"):
        data = await request.body()
        fname = urllib.parse.unquote(request.headers.get("X-Filename") or filename)
        try:
            return JSONResponse(service.save_upload(fname, data))
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve))

    @app.post("/ec/unload_vram")
    def ec_unload_vram():
        return JSONResponse(service.unload_vram())

    @app.post("/ec/idle_timeout")
    def ec_idle_timeout(payload: Dict[str, Any] = Body(...)):
        return JSONResponse(service.set_idle_timeout(int(payload.get("minutes", 30))))

    @app.post("/ec/shutdown")
    def ec_shutdown():
        return JSONResponse(service.shutdown())

    @app.post("/ec/generate_image")
    def ec_generate_image(payload: Dict[str, Any] = Body(...)):
        rec = service.run_task_sync("image", payload)
        if rec.status == "done" and rec.result:
            out = dict(rec.result)
            out["task_id"] = rec.task_id
            return JSONResponse(out)
        return JSONResponse(
            {"ok": False, "task_id": rec.task_id, "error": rec.error or "生图失败", "status_md": service.status_markdown()},
            status_code=500,
        )

    @app.get("/ec/events")
    async def ec_events():
        async def _gen():
            last_payload = ""
            hb_ts = 0.0
            while True:
                snap = service.jobs.get_progress_snapshot()
                data_str = json.dumps(snap, ensure_ascii=False)
                now = asyncio.get_event_loop().time()
                if data_str != last_payload or (now - hb_ts) >= 5.0:
                    last_payload = data_str
                    hb_ts = now
                    yield f"event: progress\ndata: {data_str}\n\n"
                await asyncio.sleep(0.35)

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/ec/artifact")
    def ec_artifact(path: str):
        try:
            cand = service.resolve_artifact(path)
        except PermissionError:
            raise HTTPException(status_code=403, detail="Forbidden path")
        if not os.path.isfile(cand):
            raise HTTPException(status_code=404, detail="Artifact not found")
        return FileResponse(cand, filename=os.path.basename(cand))

    app._ec_v2_mounted = True
    service.log_line(f"✅ 已挂载 {PROTOCOL_VERSION} ({__version__}) HTTP/SSE 全量接口")
