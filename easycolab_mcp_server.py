#!/usr/bin/env python3
"""
EasyKaggle-T4 Studio v2 · Local MCP Server (JSON-RPC 2.0 over stdio)

Shares the exact same `easycolab.core.registry`, `SettingsStore`, and `EasyColabClient`
as the desktop app — zero duplicated model tables, URL lookup, or HTTP/SSE code.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

_APP_ROOT = Path(__file__).resolve().parent
if str(_APP_ROOT) not in sys.path:
    sys.path.insert(0, str(_APP_ROOT))

from easycolab import __version__
from easycolab.client import EasyColabClient
from easycolab.core.config import SettingsStore, detect_local_paths
from easycolab.core.os_shell import apply_windows_runtime_bootstrap, detect_medium_python
from easycolab.core.registry import IMAGE_MODEL_LIST, RATIO_ALIASES, VIDEO_MODEL_LIST, resolve_image_model, resolve_ratio

apply_windows_runtime_bootstrap(_APP_ROOT)

_PATHS = detect_local_paths(_APP_ROOT)
_STORE = SettingsStore(_PATHS.settings_file, _PATHS.fallback_settings_file)


def _get_client(explicit_url: str = "") -> Optional[EasyColabClient]:
    url = _STORE.resolve_cloud_url(explicit_url)
    if not url:
        return None
    return EasyColabClient(url)


def tool_get_gpu_status(args: Dict[str, Any]) -> Dict[str, Any]:
    cli = _get_client(str(args.get("url") or ""))
    if cli is None:
        return {"ok": False, "error": "未找到已连接的云端公网地址。请先在桌面端连接节点，或传入 url 参数 / 设置 EASYCOLAB_URL。"}
    try:
        data = cli.connect()
        data["cloud_url"] = cli.base_url
        return data
    except Exception as e:
        return {"ok": False, "cloud_url": cli.base_url, "error": str(e)}
    finally:
        cli.close()


def tool_get_generation_progress(args: Dict[str, Any]) -> Dict[str, Any]:
    cli = _get_client(str(args.get("url") or ""))
    if cli is None:
        return {"ok": False, "error": "未找到已连接的云端公网地址。"}
    try:
        res = cli.progress()
        res["cloud_url"] = cli.base_url
        return res
    except Exception as e:
        return {"ok": False, "cloud_url": cli.base_url, "error": str(e)}
    finally:
        cli.close()


def tool_list_image_models(args: Dict[str, Any]) -> Dict[str, Any]:
    cli = _get_client(str(args.get("url") or ""))
    remote_models = None
    url = ""
    if cli is not None:
        url = cli.base_url
        try:
            remote_models = cli.models()
        except Exception:
            pass
        finally:
            cli.close()
    return {
        "ok": True,
        "cloud_url": url,
        "recommended_aliases": [m.to_dict() for m in IMAGE_MODEL_LIST],
        "video_models": [v.to_dict() for v in VIDEO_MODEL_LIST],
        "ratios": RATIO_ALIASES,
        "remote_catalog": remote_models,
    }


def tool_generate_image(args: Dict[str, Any]) -> Dict[str, Any]:
    prompt = str(args.get("prompt") or "").strip()
    if not prompt:
        return {"ok": False, "error": "prompt 不能为空"}
    cli = _get_client(str(args.get("url") or ""))
    if cli is None:
        return {"ok": False, "error": "未找到已连接的云端公网地址。请先连接云端节点或传入 url 参数。"}
    spec = resolve_image_model(str(args.get("model") or "flux2_klein"))
    ratio_label, _ = resolve_ratio(str(args.get("ratio") or "1:1"))
    try:
        res = cli.generate_image(
            prompt=prompt,
            model=spec.id,
            ratio=ratio_label,
            neg_prompt=str(args.get("neg_prompt") or ""),
            steps=int(args["steps"]) if args.get("steps") is not None else spec.steps,
            cfg_scale=float(args["cfg_scale"]) if args.get("cfg_scale") is not None else spec.cfg,
            seed=int(args.get("seed") or 42),
            randomize_seed=bool(args.get("randomize_seed", True)),
            dest_dir=_PATHS.img_dir,
            fallback_dir=_PATHS.fallback_out_root,
            output_path=str(args.get("output_path") or "").strip(),
        )
        return {
            "ok": True,
            "protocol": res.protocol,
            "task_id": res.task_id,
            "cloud_url": cli.base_url,
            "model": spec.api_label,
            "ratio": ratio_label,
            "seed": res.seed,
            "elapsed_sec": res.elapsed_sec,
            "local_path": str(res.local_path) if res.local_path else "",
            "log": res.log,
        }
    except Exception as e:
        return {"ok": False, "cloud_url": cli.base_url, "error": str(e)}
    finally:
        cli.close()


def tool_generate_video(args: Dict[str, Any]) -> Dict[str, Any]:
    prompt = str(args.get("prompt") or "").strip()
    if not prompt:
        return {"ok": False, "error": "prompt 不能为空"}
    cli = _get_client(str(args.get("url") or ""))
    if cli is None:
        return {"ok": False, "error": "未找到已连接的云端公网地址。"}
    try:
        res = cli.generate_video(
            prompt=prompt,
            model=str(args.get("model") or "wan21"),
            resolution=str(args.get("resolution") or "640 × 384 (16:9 省显存快速 · T4 推荐)"),
            neg_prompt=str(args.get("neg_prompt") or ""),
            init_image_path=str(args.get("init_image_path") or ""),
            num_frames=int(args.get("num_frames") or 33),
            dest_dir=_PATHS.vid_dir,
            fallback_dir=_PATHS.fallback_out_root,
            output_path=str(args.get("output_path") or "").strip(),
        )
        return {
            "ok": True,
            "protocol": res.protocol,
            "task_id": res.task_id,
            "cloud_url": cli.base_url,
            "seed": res.seed,
            "elapsed_sec": res.elapsed_sec,
            "local_path": str(res.local_path) if res.local_path else "",
            "log": res.log,
        }
    except Exception as e:
        return {"ok": False, "cloud_url": cli.base_url, "error": str(e)}
    finally:
        cli.close()


def tool_generate_edge_tts(args: Dict[str, Any]) -> Dict[str, Any]:
    text = str(args.get("text") or "").strip()
    if not text:
        return {"ok": False, "error": "text 不能为空"}
    cli = _get_client(str(args.get("url") or ""))
    if cli is None:
        return {"ok": False, "error": "未找到已连接的云端公网地址。"}
    try:
        res = cli.generate_audio(
            engine="edge",
            params={
                "text": text,
                "voice": str(args.get("voice") or "晓晓 · 温暖自然女声 (中文普通话)"),
                "rate_pct": int(args.get("rate_pct") or 0),
                "pitch_hz": int(args.get("pitch_hz") or 0),
            },
            dest_dir=_PATHS.aud_dir,
            fallback_dir=_PATHS.fallback_out_root,
            output_path=str(args.get("output_path") or "").strip(),
        )
        return {
            "ok": True,
            "protocol": res.protocol,
            "task_id": res.task_id,
            "local_path": str(res.local_path) if res.local_path else "",
            "log": res.log,
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}
    finally:
        cli.close()


def tool_list_tasks(args: Dict[str, Any]) -> Dict[str, Any]:
    cli = _get_client(str(args.get("url") or ""))
    if cli is None:
        return {"ok": False, "error": "未找到已连接的云端公网地址。"}
    try:
        return cli.list_tasks(limit=int(args.get("limit") or 20))
    except Exception as e:
        return {"ok": False, "error": str(e)}
    finally:
        cli.close()


def tool_cancel_task(args: Dict[str, Any]) -> Dict[str, Any]:
    tid = str(args.get("task_id") or "").strip()
    if not tid:
        return {"ok": False, "error": "task_id 不能为空"}
    cli = _get_client(str(args.get("url") or ""))
    if cli is None:
        return {"ok": False, "error": "未找到已连接的云端公网地址。"}
    try:
        return cli.cancel_task(tid)
    except Exception as e:
        return {"ok": False, "error": str(e)}
    finally:
        cli.close()


def tool_unload_vram(args: Dict[str, Any]) -> Dict[str, Any]:
    cli = _get_client(str(args.get("url") or ""))
    if cli is None:
        return {"ok": False, "error": "未找到已连接的云端公网地址。"}
    try:
        return cli.unload_vram()
    except Exception as e:
        return {"ok": False, "error": str(e)}
    finally:
        cli.close()


TOOLS: List[Dict[str, Any]] = [
    {
        "name": "get_gpu_status",
        "description": "查询当前连接的 EasyKaggle-T4 云端 GPU 状态（显卡型号、显存、协议版本、队列深度与常驻模型）。",
        "inputSchema": {"type": "object", "properties": {"url": {"type": "string"}}},
    },
    {
        "name": "list_image_models",
        "description": "列出支持的开源生图/视频模型与推荐步数/CFG/画幅比例。",
        "inputSchema": {"type": "object", "properties": {"url": {"type": "string"}}},
    },
    {
        "name": "generate_image",
        "description": "通过异步队列调用云端 GPU 生成高清图片并自动保存到本地磁盘（免网关超时）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "model": {"type": "string", "default": "flux2_klein"},
                "ratio": {"type": "string", "default": "1:1"},
                "neg_prompt": {"type": "string"},
                "steps": {"type": "integer"},
                "cfg_scale": {"type": "number"},
                "seed": {"type": "integer"},
                "randomize_seed": {"type": "boolean", "default": True},
                "output_path": {"type": "string"},
                "url": {"type": "string"},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "generate_video",
        "description": "通过异步队列调用云端 GPU 生成 AI 视频（支持 Wan2.1 / LTX T2V / LTX I2V）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "model": {"type": "string", "default": "wan21"},
                "resolution": {"type": "string"},
                "neg_prompt": {"type": "string"},
                "init_image_path": {"type": "string"},
                "num_frames": {"type": "integer", "default": 33},
                "output_path": {"type": "string"},
                "url": {"type": "string"},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "generate_edge_tts",
        "description": "调用云端生成零显存 Edge-TTS 主播配音并保存到本地。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "voice": {"type": "string"},
                "rate_pct": {"type": "integer", "default": 0},
                "pitch_hz": {"type": "integer", "default": 0},
                "output_path": {"type": "string"},
                "url": {"type": "string"},
            },
            "required": ["text"],
        },
    },
    {
        "name": "get_generation_progress",
        "description": "查询云端当前任务的实时下载与采样进度。",
        "inputSchema": {"type": "object", "properties": {"url": {"type": "string"}}},
    },
    {
        "name": "list_tasks",
        "description": "列出云端近期异步任务队列与历史状态。",
        "inputSchema": {"type": "object", "properties": {"limit": {"type": "integer", "default": 20}, "url": {"type": "string"}}},
    },
    {
        "name": "cancel_task",
        "description": "取消排队中或正在采样的云端任务。",
        "inputSchema": {
            "type": "object",
            "properties": {"task_id": {"type": "string"}, "url": {"type": "string"}},
            "required": ["task_id"],
        },
    },
    {
        "name": "unload_vram",
        "description": "通知云端 GPU 卸载常驻模型并释放显存。",
        "inputSchema": {"type": "object", "properties": {"url": {"type": "string"}}},
    },
]

TOOL_HANDLERS = {
    "get_gpu_status": tool_get_gpu_status,
    "list_image_models": tool_list_image_models,
    "generate_image": tool_generate_image,
    "generate_video": tool_generate_video,
    "generate_edge_tts": tool_generate_edge_tts,
    "get_generation_progress": tool_get_generation_progress,
    "list_tasks": tool_list_tasks,
    "cancel_task": tool_cancel_task,
    "unload_vram": tool_unload_vram,
}


def _handle_rpc(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    req_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": params.get("protocolVersion") or "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "easykaggle-t4-studio", "version": __version__},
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
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown tool: {name}"}}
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
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def print_mcp_config() -> None:
    snippet = {
        "mcpServers": {
            "easykaggle-t4": {
                "command": detect_medium_python(_APP_ROOT),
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
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {e}"}}, ensure_ascii=False) + "\n")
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
