#!/usr/bin/env python3
"""
EasyKaggle-T4 Studio · 本地轻量 MCP Server (JSON-RPC 2.0 over stdio)

让 Antigravity / Cursor / Claude Desktop 等支持 MCP 的 AI 客户端直接调用你当前连接的
AMD Radeon Cloud (48G) / 魔搭 (192G) / Kaggle (T4×2) / Colab 云端 GPU 生成图片并自动落盘到本地。

特性：
  - 零 Node.js / 零额外包依赖（仅使用 Python 标准库 + requests）
  - 自动读取桌面端最新保存的 settings.json 云端公网地址（也可通过 EASYCOLAB_URL 指定）
  - 优先走服务端原生 /ec/* HTTP API，兼容旧版服务端自动回退 gradio_client
  - 支持 --print-config 一键输出标准 mcpServers 配置 JSON
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

APP_DIR = Path(__file__).resolve().parent
if os.name == "nt":
    _venv_sp = APP_DIR / ".venv" / "Lib" / "site-packages"
    if _venv_sp.is_dir() and str(_venv_sp) not in sys.path:
        sys.path.insert(0, str(_venv_sp))

LOCAL_OUT_ROOT = Path(os.path.expanduser("~")) / "Videos" / "EasyColab_T4"
LOCAL_IMG_DIR = LOCAL_OUT_ROOT / "images"
FALLBACK_OUT_ROOT = APP_DIR / "outputs"
SETTINGS_CANDIDATES = (LOCAL_OUT_ROOT / "settings.json", APP_DIR / "settings.json")

RATIO_MAP = {
    "1:1": "1:1 方形 (1024 × 1024)",
    "16:9": "16:9 横屏 (1024 × 576)",
    "9:16": "9:16 竖屏壁纸/短视频 (576 × 1024)",
    "3:4": "3:4 竖版海报 (768 × 1024)",
    "4:3": "4:3 横版配图 (1024 × 768)",
    "768": "快速预览 (768 × 768)",
    "preview": "快速预览 (768 × 768)",
}

MODEL_CATALOG = [
    {
        "alias": "flux2_klein",
        "label": "FLUX.2 Klein 4B (Apache-2.0 · 中英文极速旗舰 · 4步)",
        "steps": 4,
        "cfg": 1.0,
        "chinese": True,
        "notes": "首选高速商业质感模型，4 步出图约 6~10 秒，免鉴权",
    },
    {
        "alias": "qwen_image_21",
        "label": "Qwen-Image 2.1 Turbo (7B DiT · 中文海报/排版王者 · 8步)",
        "steps": 8,
        "cfg": 1.0,
        "chinese": True,
        "notes": "中文海报/中英排版/新中式美学首选（需 48G/192G 节点）",
    },
    {
        "alias": "sana_sprint",
        "label": "SANA-Sprint 1.6B (Apache-2.0 · 2步4秒超快草图)",
        "steps": 2,
        "cfg": 4.5,
        "chinese": False,
        "notes": "2 步约 4 秒超快灵感探索",
    },
    {
        "alias": "realvisxl",
        "label": "RealVisXL V5.0 Lightning (写实摄影极速 · 6步 · T4推荐)",
        "steps": 6,
        "cfg": 1.8,
        "chinese": False,
        "notes": "经典 SDXL 写实人像/产品摄影",
    },
    {
        "alias": "z_image_turbo",
        "label": "Z-Image-Turbo (4-bit · 中英文/海报极强 · 9步 · 较慢)",
        "steps": 9,
        "cfg": 0.0,
        "chinese": True,
        "notes": "中英文海报直出文字（大显存节点自动走满血 BF16）",
    },
    {
        "alias": "animagine4",
        "label": "Animagine XL 4.0 (二次元/日漫插画 · 25步)",
        "steps": 25,
        "cfg": 5.5,
        "chinese": False,
        "notes": "二次元/日漫插画旗舰",
    },
    {
        "alias": "flux_schnell",
        "label": "FLUX.1-schnell (4-bit NF4 · 开源旗舰极速 · 4步)",
        "steps": 4,
        "cfg": 0.0,
        "chinese": False,
        "notes": "FLUX.1 4 步极速版",
    },
    {
        "alias": "juggernaut_x",
        "label": "Juggernaut X v10 (电影级写实大片 · 28步)",
        "steps": 28,
        "cfg": 5.0,
        "chinese": False,
        "notes": "电影感写实大片",
    },
    {
        "alias": "kolors",
        "label": "Kolors 可图 (FP16 · 原生中文/国潮写实 · 25步)",
        "steps": 25,
        "cfg": 5.0,
        "chinese": True,
        "notes": "国潮与古风中文写实",
    },
]


def _resolve_cloud_url(explicit_url: str = "") -> str:
    u = (explicit_url or os.environ.get("EASYCOLAB_URL") or "").strip().rstrip("/")
    if u.startswith("http"):
        return u
    existing = [p for p in SETTINGS_CANDIDATES if p.is_file()]
    existing.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for sf in existing:
        try:
            data = json.loads(sf.read_text(encoding="utf-8"))
            active = (data.get("active_node") or "").strip()
            nu = data.get("node_urls") or {}
            cand = (nu.get(active) or data.get("gradio_url") or "").strip().rstrip("/")
            if cand.startswith("http"):
                return cand
            for k in ("amd_radeon", "modelscope", "kaggle", "colab", "custom"):
                v = (nu.get(k) or "").strip().rstrip("/")
                if v.startswith("http"):
                    return v
        except Exception:
            continue
    return ""


def _resolve_model(model_arg: str) -> Dict[str, Any]:
    raw = (model_arg or "flux2_klein").strip()
    low = raw.lower()
    for item in MODEL_CATALOG:
        if low == item["alias"] or raw == item["label"] or low in item["label"].lower():
            return item
    return MODEL_CATALOG[0]


def _resolve_ratio(ratio_arg: str) -> str:
    raw = (ratio_arg or "1:1").strip()
    if raw in RATIO_MAP.values():
        return raw
    return RATIO_MAP.get(raw.lower(), RATIO_MAP["1:1"])


def _save_image_bytes(content: bytes, prefix: str = "mcp_img", output_path: str = "") -> Path:
    if output_path:
        dst = Path(output_path).expanduser().resolve()
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(content)
        return dst
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"{prefix}_{ts}.png"
    try:
        LOCAL_IMG_DIR.mkdir(parents=True, exist_ok=True)
        dst = LOCAL_IMG_DIR / fname
        dst.write_bytes(content)
        return dst
    except PermissionError:
        FALLBACK_OUT_ROOT.mkdir(parents=True, exist_ok=True)
        dst = FALLBACK_OUT_ROOT / fname
        dst.write_bytes(content)
        return dst


def tool_get_gpu_status(args: Dict[str, Any]) -> Dict[str, Any]:
    import requests

    url = _resolve_cloud_url(args.get("url", ""))
    if not url:
        return {"ok": False, "error": "未找到已连接的云端公网地址。请先在 EasyKaggle-T4 桌面端连接节点，或传入 url 参数 / 设置 EASYCOLAB_URL。"}
    try:
        r = requests.get(f"{url}/ec/health", timeout=10)
        if r.status_code == 200:
            data = r.json()
            data["cloud_url"] = url
            return data
    except Exception:
        pass
    try:
        from gradio_client import Client

        cli = Client(url, verbose=False)
        st = cli.predict(api_name="/get_status")
        return {"ok": True, "cloud_url": url, "protocol": "gradio-legacy", "status_md": str(st)}
    except Exception as e:
        return {"ok": False, "cloud_url": url, "error": f"连接云端失败：{e}"}


def tool_get_generation_progress(args: Dict[str, Any]) -> Dict[str, Any]:
    import requests

    url = _resolve_cloud_url(args.get("url", ""))
    if not url:
        return {"ok": False, "error": "未找到已连接的云端公网地址。"}
    try:
        r = requests.get(f"{url}/ec/progress", timeout=8)
        if r.status_code == 200:
            res = r.json()
            res["cloud_url"] = url
            return res
        return {"ok": False, "cloud_url": url, "error": f"远端返回 HTTP {r.status_code}（若为旧版服务端请重新运行一键启动 Cell 更新）"}
    except Exception as e:
        return {"ok": False, "cloud_url": url, "error": str(e)}


def tool_list_image_models(args: Dict[str, Any]) -> Dict[str, Any]:
    import requests

    url = _resolve_cloud_url(args.get("url", ""))
    remote_models = None
    if url:
        try:
            r = requests.get(f"{url}/ec/models", timeout=6)
            if r.status_code == 200:
                remote_models = r.json()
        except Exception:
            pass
    return {
        "ok": True,
        "cloud_url": url,
        "recommended_aliases": MODEL_CATALOG,
        "ratios": RATIO_MAP,
        "remote_catalog": remote_models,
    }


def tool_generate_image(args: Dict[str, Any]) -> Dict[str, Any]:
    import requests

    prompt = str(args.get("prompt") or "").strip()
    if not prompt:
        return {"ok": False, "error": "prompt 不能为空"}
    url = _resolve_cloud_url(args.get("url", ""))
    if not url:
        return {"ok": False, "error": "未找到已连接的云端公网地址。请先连接云端节点或传入 url 参数。"}

    spec = _resolve_model(str(args.get("model") or "flux2_klein"))
    ratio_label = _resolve_ratio(str(args.get("ratio") or "1:1"))
    neg_prompt = str(args.get("neg_prompt") or "")
    steps = int(args.get("steps") or spec["steps"])
    cfg_scale = float(args.get("cfg_scale") if args.get("cfg_scale") is not None else spec["cfg"])
    seed = int(args.get("seed") or 42)
    randomize_seed = bool(args.get("randomize_seed", True))
    output_path = str(args.get("output_path") or "").strip()

    t0 = time.time()
    # 1) 优先原生 /ec/generate_image HTTP 接口
    try:
        resp = requests.post(
            f"{url}/ec/generate_image",
            json={
                "model_label": spec["label"],
                "prompt": prompt,
                "neg_prompt": neg_prompt,
                "ratio_label": ratio_label,
                "steps": steps,
                "cfg_scale": cfg_scale,
                "seed": seed,
                "randomize_seed": randomize_seed,
            },
            timeout=1800,
        )
        if resp.status_code == 200:
            j = resp.json()
            if j.get("ok") and j.get("artifact_url"):
                art = requests.get(f"{url}{j['artifact_url']}", timeout=120)
                art.raise_for_status()
                saved = _save_image_bytes(art.content, prefix=f"mcp_{spec['alias']}", output_path=output_path)
                return {
                    "ok": True,
                    "protocol": "ec-http-v1",
                    "cloud_url": url,
                    "model": spec["label"],
                    "ratio": ratio_label,
                    "seed": j.get("seed"),
                    "elapsed_sec": round(time.time() - t0, 2),
                    "local_path": str(saved),
                    "log": j.get("log", ""),
                }
            return {"ok": False, "error": j.get("error") or "生图返回异常"}
        if resp.status_code not in (404, 405):
            return {"ok": False, "error": f"HTTP {resp.status_code}: {resp.text[:500]}"}
    except Exception as http_err:
        # 若连接已拒/超时则直接报错，仅在旧版 404/405 或协议不匹配时回退 gradio_client
        if "timed out" in str(http_err).lower():
            return {"ok": False, "error": f"云端生图请求超时：{http_err}"}

    # 2) 回退旧版 gradio_client
    try:
        from gradio_client import Client

        cli = Client(url, verbose=False)
        out_img, log_txt, used_seed, _ = cli.predict(
            spec["label"], prompt, neg_prompt, ratio_label, steps, cfg_scale, seed, randomize_seed, api_name="/generate_image"
        )
        if isinstance(out_img, dict):
            out_img = out_img.get("path") or out_img.get("url")
        if isinstance(out_img, str) and os.path.isfile(out_img):
            saved = _save_image_bytes(Path(out_img).read_bytes(), prefix=f"mcp_{spec['alias']}", output_path=output_path)
        elif isinstance(out_img, str) and out_img.startswith("http"):
            art = requests.get(out_img, timeout=120)
            art.raise_for_status()
            saved = _save_image_bytes(art.content, prefix=f"mcp_{spec['alias']}", output_path=output_path)
        else:
            return {"ok": False, "error": f"未能获取生图文件：{log_txt}"}
        return {
            "ok": True,
            "protocol": "gradio-legacy",
            "cloud_url": url,
            "model": spec["label"],
            "ratio": ratio_label,
            "seed": used_seed,
            "elapsed_sec": round(time.time() - t0, 2),
            "local_path": str(saved),
            "log": log_txt,
        }
    except Exception as e:
        return {"ok": False, "error": f"生图失败：{e}"}


def tool_unload_vram(args: Dict[str, Any]) -> Dict[str, Any]:
    import requests

    url = _resolve_cloud_url(args.get("url", ""))
    if not url:
        return {"ok": False, "error": "未找到已连接的云端公网地址。"}
    try:
        r = requests.post(f"{url}/ec/unload_vram", timeout=20)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    try:
        from gradio_client import Client

        cli = Client(url, verbose=False)
        res = cli.predict(api_name="/unload_vram")
        return {"ok": True, "message": str(res[0] if isinstance(res, (list, tuple)) else res)}
    except Exception as e:
        return {"ok": False, "error": str(e)}


TOOLS: List[Dict[str, Any]] = [
    {
        "name": "get_gpu_status",
        "description": "查询当前连接的 EasyKaggle-T4 云端 GPU 状态（显卡型号、显存占用、常驻模型与实时进度）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "可选：手动指定云端公网链接；留空则自动读取桌面端 settings.json。"},
            },
        },
    },
    {
        "name": "list_image_models",
        "description": "列出当前云端支持的开源生图模型（含 FLUX.2 Klein 4B、Qwen-Image 2.1 Turbo、SANA-Sprint 等）与推荐步数/CFG/画幅比例。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "可选：云端公网链接。"},
            },
        },
    },
    {
        "name": "generate_image",
        "description": "调用云端 GPU（AMD Radeon 48G / 魔搭 192G / Kaggle / Colab）生成高清图片并自动下载保存到本地磁盘，返回本地路径。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "画面提示词（FLUX.2 Klein / Qwen-Image 2.1 / Z-Image 原生支持中文）。"},
                "model": {
                    "type": "string",
                    "description": "模型别名或全名：flux2_klein（默认，4步极速）、qwen_image_21（中文海报/排版王者）、sana_sprint（2步4秒）、realvisxl、z_image_turbo、animagine4、flux_schnell、juggernaut_x、kolors。",
                    "default": "flux2_klein",
                },
                "ratio": {
                    "type": "string",
                    "description": "画幅比例：1:1、3:4、4:3、16:9、9:16 或 preview（768x768）。",
                    "default": "1:1",
                },
                "neg_prompt": {"type": "string", "description": "可选：反向提示词（SDXL / Kolors / Qwen CFG>1 生效）。"},
                "steps": {"type": "integer", "description": "可选：推理步数（留空使用模型最佳默认步数）。"},
                "cfg_scale": {"type": "number", "description": "可选：CFG 引导强度（留空使用模型最佳默认值）。"},
                "seed": {"type": "integer", "description": "可选：固定随机种子（需同时设 randomize_seed=false）。"},
                "randomize_seed": {"type": "boolean", "description": "是否随机种子，默认 true。", "default": True},
                "output_path": {"type": "string", "description": "可选：自定义本地 PNG 保存路径；留空自动存入本地成片目录。"},
                "url": {"type": "string", "description": "可选：手动指定云端链接；留空自动读取桌面端 settings.json。"},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "get_generation_progress",
        "description": "查询云端当前生图任务的实时下载进度（MB/GB）与采样步数进度（第 i/N 步）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "可选：云端公网链接。"},
            },
        },
    },
    {
        "name": "unload_vram",
        "description": "通知云端 GPU 立即卸载常驻模型并释放显存。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "可选：云端公网链接。"},
            },
        },
    },
]

TOOL_HANDLERS = {
    "get_gpu_status": tool_get_gpu_status,
    "list_image_models": tool_list_image_models,
    "generate_image": tool_generate_image,
    "get_generation_progress": tool_get_generation_progress,
    "unload_vram": tool_unload_vram,
}


def _handle_rpc(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    req_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}

    if method == "initialize":
        client_ver = params.get("protocolVersion") or "2024-11-05"
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": client_ver,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "easykaggle-t4-studio", "version": "1.0.0"},
            },
        }
    if method == "notifications/initialized":
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        handler = TOOL_HANDLERS.get(name)
        if handler is None:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {name}"},
            }
        try:
            res = handler(arguments)
            is_err = isinstance(res, dict) and (res.get("ok") is False)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(res, ensure_ascii=False, indent=2)}],
                    "isError": is_err,
                },
            }
        except Exception as e:
            traceback.print_exc(file=sys.stderr)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False)}],
                    "isError": True,
                },
            }
    if req_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def _detect_medium_python() -> str:
    cfg = APP_DIR / ".venv" / "pyvenv.cfg"
    if cfg.is_file():
        for line in cfg.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("home"):
                parts = line.split("=", 1)
                if len(parts) == 2:
                    cand = Path(parts[1].strip()) / ("python.exe" if os.name == "nt" else "python3")
                    if cand.is_file():
                        return str(cand)
    return sys.executable


def print_mcp_config() -> None:
    py_exe = _detect_medium_python()
    snippet = {
        "mcpServers": {
            "easykaggle-t4": {
                "command": py_exe,
                "args": [str(Path(__file__).resolve())],
            }
        }
    }
    print(json.dumps(snippet, ensure_ascii=False, indent=2))


def serve_stdio() -> None:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception as e:
            err_resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {e}"},
            }
            sys.stdout.write(json.dumps(err_resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
            continue
        resp = _handle_rpc(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    if "--print-config" in sys.argv:
        print_mcp_config()
    else:
        serve_stdio()
