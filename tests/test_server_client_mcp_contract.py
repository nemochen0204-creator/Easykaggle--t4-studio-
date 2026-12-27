"""End-to-end TCP contract tests covering HTTP/SSE v2 server, EasyColabClient, and MCP RPC."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest
import requests

import easycolab_mcp_server as mcp
from easycolab.client import EasyColabClient, TaskCancelledClientError


def test_http_v2_endpoints_security_jail_and_sse(live_v2_server):
    base_url, service, _backend = live_v2_server

    # 1. Built-in dashboard HTML
    r_root = requests.get(f"{base_url}/", timeout=5)
    assert r_root.status_code == 200 and "EasyKaggle-T4 Studio" in r_root.text

    # 2. /ec/health regression check (current_model must be string, never 500)
    r_h = requests.get(f"{base_url}/ec/health", timeout=5)
    assert r_h.status_code == 200
    h = r_h.json()
    assert h["ok"] is True
    assert h["protocol"] == "ec-http-v2"
    assert isinstance(h["current_model"], str)
    assert "async_tasks" in h["capabilities"]

    # 3. /ec/models, /ec/logs, /ec/idle_timeout, /ec/unload_vram
    r_m = requests.get(f"{base_url}/ec/models", timeout=5)
    assert r_m.status_code == 200 and len(r_m.json()["image_models"]) == 10
    r_idle = requests.post(f"{base_url}/ec/idle_timeout", json={"minutes": 45}, timeout=5)
    assert r_idle.status_code == 200 and r_idle.json()["idle_minutes"] == 45
    r_un = requests.post(f"{base_url}/ec/unload_vram", timeout=5)
    assert r_un.status_code == 200 and r_un.json()["ok"] is True

    # 4. Real SSE stream yields immediate initial progress frame
    with requests.get(f"{base_url}/ec/events", stream=True, timeout=5) as sse:
        assert sse.status_code == 200
        assert "text/event-stream" in sse.headers["content-type"]
        got_data = None
        for line in sse.iter_lines(chunk_size=1, decode_unicode=True):
            if line and line.startswith("data:"):
                got_data = json.loads(line[5:].strip())
                break
        assert isinstance(got_data, dict) and "phase" in got_data

    # 5. v1 backward-compatible sync /ec/generate_image
    r_v1 = requests.post(
        f"{base_url}/ec/generate_image",
        json={"model_label": "flux2_klein", "prompt": "a red lantern", "steps": 2},
        timeout=15,
    )
    assert r_v1.status_code == 200
    j1 = r_v1.json()
    assert j1["ok"] is True and j1["artifact_url"].startswith("/ec/artifact?path=")
    r_art = requests.get(f"{base_url}{j1['artifact_url']}", timeout=5)
    assert r_art.status_code == 200 and r_art.content[:8] == b"\x89PNG\r\n\x1a\n"

    # 6. Path traversal jail on /ec/artifact MUST reject with 403
    for evil in ("../app.log", "images/../../app.log", "/etc/passwd", "C:/Windows/win.ini", "..\\app.log"):
        r_bad = requests.get(f"{base_url}/ec/artifact", params={"path": evil}, timeout=5)
        assert r_bad.status_code == 403, f"Expected 403 for {evil!r}, got {r_bad.status_code}"


def test_unified_client_full_multimodal_and_cancellation(live_v2_server, tmp_path: Path):
    base_url, _service, backend = live_v2_server
    cli = EasyColabClient(base_url)
    try:
        h = cli.connect()
        assert cli.protocol == "ec-http-v2"
        assert h["gpu"] == "NVIDIA Fake-A100 80GB"

        # Image generation with live SSE progress capture
        events = []
        img_res = cli.generate_image(
            prompt="kyoto autumn poster",
            model="flux2_klein",
            ratio="3:4",
            steps=3,
            dest_dir=tmp_path / "img",
            fallback_dir=tmp_path / "fb",
            on_progress=lambda snap: events.append(snap),
        )
        assert img_res.ok and img_res.protocol == "ec-http-v2"
        assert img_res.local_path is not None and img_res.local_path.is_file()
        assert img_res.local_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert len(events) >= 1

        # I2V video generation uploads local PNG first
        vid_res = cli.generate_video(
            prompt="camera slowly pans forward",
            model="ltx_i2v",
            init_image_path=str(img_res.local_path),
            dest_dir=tmp_path / "vid",
            fallback_dir=tmp_path / "fb",
        )
        assert vid_res.ok and vid_res.local_path is not None and vid_res.local_path.is_file()

        # Edge-TTS + F5-TTS (with reference audio upload)
        edge_res = cli.generate_audio(
            engine="edge",
            params={"text": "你好，这是测试配音"},
            dest_dir=tmp_path / "aud",
            fallback_dir=tmp_path / "fb",
        )
        assert edge_res.ok and edge_res.local_path is not None and edge_res.local_path.is_file()

        f5_res = cli.generate_audio(
            engine="f5",
            params={"ref_audio_path": str(edge_res.local_path), "gen_text": "克隆语音测试"},
            dest_dir=tmp_path / "aud",
            fallback_dir=tmp_path / "fb",
        )
        assert f5_res.ok and f5_res.local_path is not None and f5_res.local_path.is_file()

        # AV Mux uploads video + audio and downloads final MP4
        mux_res = cli.mux_av(
            video_path=str(vid_res.local_path),
            voice_path=str(edge_res.local_path),
            dest_dir=tmp_path / "mux",
            fallback_dir=tmp_path / "fb",
        )
        assert mux_res.ok and mux_res.local_path is not None and mux_res.local_path.is_file()

        # Cancellation test: slow down fake steps and cancel mid-flight
        backend.step_delay = 0.08
        cancel_ev = threading.Event()
        threading.Timer(0.12, cancel_ev.set).start()
        with pytest.raises(TaskCancelledClientError):
            cli.generate_image(
                prompt="slow task to cancel",
                model="flux2_klein",
                steps=20,
                dest_dir=tmp_path / "img",
                fallback_dir=tmp_path / "fb",
                cancel_event=cancel_ev,
            )
        assert cli.unload_vram()["ok"] is True
        assert backend.unload_calls >= 1
    finally:
        cli.close()


def test_mcp_server_jsonrpc_end_to_end(live_v2_server, tmp_path: Path):
    base_url, _service, _backend = live_v2_server

    init_resp = mcp._handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp["result"]["serverInfo"]["name"] == "easykaggle-t4-studio"

    list_resp = mcp._handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tool_names = {t["name"] for t in list_resp["result"]["tools"]}
    assert {"get_gpu_status", "list_image_models", "generate_image", "generate_video", "generate_edge_tts", "list_tasks", "cancel_task", "unload_vram"}.issubset(tool_names)

    st_resp = mcp._handle_rpc(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "get_gpu_status", "arguments": {"url": base_url}}}
    )
    st_data = json.loads(st_resp["result"]["content"][0]["text"])
    assert st_resp["result"]["isError"] is False
    assert st_data["ok"] is True and st_data["protocol"] == "ec-http-v2"

    out_png = tmp_path / "mcp_out.png"
    gen_resp = mcp._handle_rpc(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "generate_image",
                "arguments": {"url": base_url, "prompt": "mcp test poster", "model": "sana_sprint", "output_path": str(out_png)},
            },
        }
    )
    gen_data = json.loads(gen_resp["result"]["content"][0]["text"])
    assert gen_resp["result"]["isError"] is False
    assert gen_data["ok"] is True and out_png.is_file()
    assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    tasks_resp = mcp._handle_rpc(
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "list_tasks", "arguments": {"url": base_url}}}
    )
    tasks_data = json.loads(tasks_resp["result"]["content"][0]["text"])
    assert tasks_data["ok"] is True and len(tasks_data["tasks"]) >= 1
