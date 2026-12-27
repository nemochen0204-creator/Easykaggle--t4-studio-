#!/usr/bin/env python3
"""
EasyColab-T4 Local Kaggle Bridge
支持：
  - status         : 检测本地 KGAT access_token 或 kaggle.json 凭据状态，并查询实时 GPU 剩余额度
  - save_token     : 校验并保存传统 kaggle.json 凭据文件
  - save_api_token : 保存新版 KGAT_... Access Token（~/.kaggle/access_token）
  - kernel_status  : 查询 Kaggle Kernel 运行状态
  - cleanup_queued : 一键删除排队中的 easycolab-t4x2-* 临时内核（绝不碰用户原有笔记本）
  - wake_kaggle    :
      * interactive 模式（默认，绕开 Kaggle 免费批处理长期 QUEUED 拥堵）：
        2 秒 Quick Save 推送最新服务端到 <username>/easycolab-t4x2-server ->
        自动弹出编辑页（仅需点一次 Run All，零复制粘贴、不碰原有 Notebook） ->
        实时拉取云端日志并自动回传 WAKE_URL 直连桌面端！
      * batch 模式（可选）：直接推送后台批处理内核并轮询状态与回传通道
"""

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
import zlib
from pathlib import Path
from typing import Dict, Optional, Tuple

if os.name == "nt":
    _dll_dir = os.path.join(sys.base_prefix, "DLLs")
    if os.path.isdir(_dll_dir):
        try:
            os.add_dll_directory(_dll_dir)
        except Exception:
            pass
        os.environ["PATH"] = _dll_dir + os.pathsep + os.environ.get("PATH", "")

import requests

for _s in ("stdout", "stderr"):
    _stream = getattr(sys, _s, None)
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

try:
    _proxies = urllib.request.getproxies()
    for _k in ("http", "https"):
        if _k in _proxies and _proxies[_k]:
            os.environ.setdefault(f"{_k}_proxy", _proxies[_k])
            os.environ.setdefault(f"{_k.upper()}_PROXY", _proxies[_k])
except Exception:
    pass

IS_FROZEN = bool(getattr(sys, "frozen", False))
APP_DIR = Path(sys.executable).resolve().parent if IS_FROZEN else Path(__file__).resolve().parent
RESOURCE_DIR = Path(getattr(sys, "_MEIPASS", APP_DIR))
HOME_KAGGLE_DIR = Path.home() / ".kaggle"
LOCAL_KAGGLE_DIR = (Path.home() / "Videos" / "EasyColab_T4" / ".kaggle") if IS_FROZEN else (APP_DIR / ".kaggle")
HOME_TOKEN_PATH = HOME_KAGGLE_DIR / "kaggle.json"
LOCAL_TOKEN_PATH = LOCAL_KAGGLE_DIR / "kaggle.json"
HOME_ACCESS_TOKEN_PATH = HOME_KAGGLE_DIR / "access_token"
LOCAL_ACCESS_TOKEN_PATH = LOCAL_KAGGLE_DIR / "access_token"
HOME_USERNAME_PATH = HOME_KAGGLE_DIR / "username.txt"
LOCAL_USERNAME_PATH = LOCAL_KAGGLE_DIR / "username.txt"
DEFAULT_KAGGLE_USERNAME = ""
BEACON_API_BASE = "https://api.restful-api.dev/objects"


def _read_saved_username() -> str:
    env_user = (os.environ.get("KAGGLE_USERNAME") or "").strip()
    if env_user:
        return env_user
    for p in (HOME_USERNAME_PATH, LOCAL_USERNAME_PATH):
        if p.is_file():
            try:
                u = p.read_text(encoding="utf-8").strip()
                if u:
                    return u
            except Exception:
                pass
    for p in (HOME_TOKEN_PATH, LOCAL_TOKEN_PATH):
        if p.is_file():
            try:
                u = str(json.loads(p.read_text(encoding="utf-8")).get("username") or "").strip()
                if u:
                    return u
            except Exception:
                pass
    return DEFAULT_KAGGLE_USERNAME


def _load_kaggle_creds() -> Tuple[str, str, str, str]:
    """按优先级读取 Kaggle 凭据，返回 (auth_type, username, secret, token_path)。"""
    env_tok = (os.environ.get("KAGGLE_API_TOKEN") or "").strip()
    if env_tok:
        return "access_token", _read_saved_username(), env_tok, "env:KAGGLE_API_TOKEN"

    for cand in (HOME_ACCESS_TOKEN_PATH, LOCAL_ACCESS_TOKEN_PATH):
        if cand.is_file():
            try:
                tok = cand.read_text(encoding="utf-8").strip()
                if tok:
                    return "access_token", _read_saved_username(), tok, str(cand)
            except Exception:
                pass

    env_user = (os.environ.get("KAGGLE_USERNAME") or "").strip()
    env_key = (os.environ.get("KAGGLE_KEY") or "").strip()
    if env_user and env_key:
        return "legacy_json", env_user, env_key, "env:KAGGLE_USERNAME/KAGGLE_KEY"

    for cand in (HOME_TOKEN_PATH, LOCAL_TOKEN_PATH):
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                u = str(data.get("username") or "").strip()
                k = str(data.get("key") or "").strip()
                if u and k:
                    return "legacy_json", u, k, str(cand)
            except Exception:
                pass

    return "", "", "", ""


def _get_authed_kaggle_api(auth_type: str, username: str, secret: str, token_path: str = ""):
    if auth_type == "access_token":
        os.environ["KAGGLE_API_TOKEN"] = secret
    else:
        os.environ["KAGGLE_USERNAME"] = username
        os.environ["KAGGLE_KEY"] = secret
    if token_path and not token_path.startswith("env:"):
        os.environ["KAGGLE_CONFIG_DIR"] = str(Path(token_path).parent)
    import kaggle

    kaggle.api.authenticate()
    return kaggle.api


def _parse_seconds(val) -> float:
    if val is None:
        return 0.0
    if isinstance(val, (int, float)):
        return float(val)
    if hasattr(val, "total_seconds"):
        return float(val.total_seconds())
    s = str(val).strip().rstrip("s")
    # Kaggle sometimes serializes duration as "2400.771.0"
    m = re.match(r"^(\d+(?:\.\d+)?)", s)
    return float(m.group(1)) if m else 0.0


def _fetch_gpu_quota(auth_type: str, username: str, secret: str, token_path: str = "") -> Dict[str, object]:
    try:
        api = _get_authed_kaggle_api(auth_type, username, secret, token_path)
        from kagglesdk.kernels.types import kernels_api_service as kt

        with api.build_kaggle_client() as client:
            resp = client.kernels.kernels_api_client.get_accelerator_quota_statistics(
                kt.ApiGetAcceleratorQuotaStatisticsRequest()
            )
        gq = getattr(resp, "gpu_quota", None) or getattr(resp, "gpuQuota", None)
        if not gq:
            return {}
        used_s = _parse_seconds(getattr(gq, "time_used", None) or getattr(gq, "timeUsed", 0))
        total_s = _parse_seconds(getattr(gq, "total_time_allowed", None) or getattr(gq, "totalTimeAllowed", 0))
        rem_s = max(0.0, total_s - used_s)
        return {
            "gpu_used_hours": round(used_s / 3600.0, 2),
            "gpu_total_hours": round(total_s / 3600.0, 2),
            "gpu_remaining_hours": round(rem_s / 3600.0, 2),
        }
    except Exception:
        return {}


def cmd_status() -> None:
    auth_type, username, secret, token_path = _load_kaggle_creds()
    out: Dict[str, object] = {
        "ok": True,
        "configured": bool(auth_type and secret),
        "auth_type": auth_type,
        "username": username,
        "token_path": token_path,
    }
    if out["configured"]:
        out.update(_fetch_gpu_quota(auth_type, username, secret, token_path))
    print(json.dumps(out, ensure_ascii=False))


def cmd_save_api_token(token: str, username: str = "") -> None:
    tok = (token or "").strip()
    if not tok:
        print(json.dumps({"ok": False, "error": "API Token 不能为空"}, ensure_ascii=False))
        return

    uname = (username or "").strip() or _read_saved_username()
    target = HOME_ACCESS_TOKEN_PATH
    uname_target = HOME_USERNAME_PATH
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(tok, encoding="utf-8")
        if uname:
            uname_target.write_text(uname, encoding="utf-8")
        try:
            os.chmod(target, 0o600)
        except Exception:
            pass
    except PermissionError:
        target = LOCAL_ACCESS_TOKEN_PATH
        uname_target = LOCAL_USERNAME_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(tok, encoding="utf-8")
        if uname:
            uname_target.write_text(uname, encoding="utf-8")

    print(
        json.dumps(
            {
                "ok": True,
                "auth_type": "access_token",
                "username": uname,
                "token_path": str(target),
            },
            ensure_ascii=False,
        )
    )


def cmd_save_token(json_file: str) -> None:
    src = Path(json_file)
    if not src.is_file():
        print(json.dumps({"ok": False, "error": f"文件不存在: {json_file}"}, ensure_ascii=False))
        return

    try:
        data = json.loads(src.read_text(encoding="utf-8-sig"))
    except Exception as e:
        print(json.dumps({"ok": False, "error": f"无法解析 JSON: {e}"}, ensure_ascii=False))
        return

    username = str(data.get("username") or "").strip()
    key = str(data.get("key") or "").strip()
    if not username or not key:
        print(json.dumps({"ok": False, "error": "kaggle.json 必须包含有效的 username 和 key 字段"}, ensure_ascii=False))
        return

    payload = json.dumps({"username": username, "key": key}, ensure_ascii=False, indent=2)
    target = HOME_TOKEN_PATH
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(payload, encoding="utf-8")
        HOME_USERNAME_PATH.write_text(username, encoding="utf-8")
        try:
            os.chmod(target, 0o600)
        except Exception:
            pass
    except PermissionError:
        target = LOCAL_TOKEN_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(payload, encoding="utf-8")
        LOCAL_USERNAME_PATH.write_text(username, encoding="utf-8")

    print(
        json.dumps(
            {
                "ok": True,
                "auth_type": "legacy_json",
                "username": username,
                "token_path": str(target),
            },
            ensure_ascii=False,
        )
    )


def _fetch_kernel_status(
    auth_type: str, username: str, secret: str, user_slug: str, kernel_slug: str, token_path: str = ""
) -> Tuple[bool, dict]:
    try:
        api = _get_authed_kaggle_api(auth_type, username, secret, token_path)
        st = api.kernels_status(f"{user_slug}/{kernel_slug}")
        if isinstance(st, dict):
            status_val = st.get("status")
            failure_msg = st.get("failureMessage") or st.get("failure_message")
        else:
            status_val = getattr(st, "status", None)
            failure_msg = getattr(st, "failureMessage", None) or getattr(st, "failure_message", None)
        return True, {"status": str(status_val or ""), "failureMessage": str(failure_msg or "")}
    except Exception as e:
        return False, {"error": str(e)}


def _fetch_kernel_logs(
    auth_type: str, username: str, secret: str, user_slug: str, kernel_slug: str, token_path: str = ""
) -> str:
    try:
        api = _get_authed_kaggle_api(auth_type, username, secret, token_path)
        logs = api.kernels_logs(f"{user_slug}/{kernel_slug}")
        return str(logs or "")
    except Exception:
        return ""


def cmd_kernel_status(slug: str) -> None:
    auth_type, username, secret, token_path = _load_kaggle_creds()
    if not auth_type:
        print(json.dumps({"ok": False, "error": "尚未配置 Kaggle API Token"}, ensure_ascii=False))
        return

    slug_clean = slug.strip().strip("/")
    parts = [p for p in slug_clean.split("/") if p]
    if len(parts) < 2:
        print(json.dumps({"ok": False, "error": f"无效的 kernel slug: {slug}"}, ensure_ascii=False))
        return

    ok, data = _fetch_kernel_status(auth_type, username, secret, parts[-2], parts[-1], token_path)
    if ok:
        print(json.dumps({"ok": True, "data": data}, ensure_ascii=False))
    else:
        print(json.dumps({"ok": False, **data}, ensure_ascii=False))


def _create_beacon() -> Tuple[str, str]:
    """创建有状态 JSON 信标（api.restful-api.dev）与备用 ppng 管道名，避免轮询竞态与 ntfy 代理超时。"""
    ppng_ch = "ec_" + uuid.uuid4().hex
    beacon_url = ""
    for _ in range(2):
        try:
            r = requests.post(
                BEACON_API_BASE,
                json={"name": "easycolab_t4x2", "data": {"status": "waiting", "url": "", "logs": []}},
                timeout=10,
            )
            if r.status_code in (200, 201):
                oid = (r.json() or {}).get("id")
                if oid:
                    beacon_url = f"{BEACON_API_BASE}/{oid}"
                    break
        except Exception:
            time.sleep(0.8)
    return beacon_url, ppng_ch


def _build_kaggle_push_script(app_py_path: str, beacon_url: str, ppng_ch: str) -> str:
    app_bytes = Path(app_py_path).read_text(encoding="utf-8").encode("utf-8")
    b64_payload = base64.b64encode(zlib.compress(app_bytes, 9)).decode("ascii")
    lines = [
        "# EasyColab-T4 Auto Kaggle Server Runner (Interactive / Batch 通用)",
        "import base64, json, os, re, subprocess, sys, threading, time, urllib.request, zlib",
        f"_PAYLOAD = {b64_payload!r}",
        f"_BEACON_URL = {beacon_url!r}",
        f"_PPNG_URL = 'https://ppng.io/{ppng_ch}'",
        f"_NTFY_URL = 'https://ntfy.sh/{ppng_ch}'",
        "_APP_PATH = '/kaggle/working/easycolab_t4_app.py'",
        "_LOGS = []",
        "_FOUND_URL = ''",
        "",
        "def _push_beacon(log_msg='', url=''):",
        "    global _FOUND_URL",
        "    if log_msg:",
        "        print(log_msg, flush=True)",
        "        _LOGS.append(log_msg)",
        "    if url:",
        "        _FOUND_URL = url",
        "    if _BEACON_URL:",
        "        body = json.dumps({'name': 'easycolab_t4x2', 'data': {'status': 'ready' if _FOUND_URL else 'booting', 'url': _FOUND_URL, 'logs': _LOGS[-12:]}}).encode('utf-8')",
        "        for _ in range(2):",
        "            try:",
        "                req = urllib.request.Request(_BEACON_URL, data=body, headers={'Content-Type': 'application/json'}, method='PUT')",
        "                urllib.request.urlopen(req, timeout=8).read()",
        "                break",
        "            except Exception:",
        "                time.sleep(0.8)",
        "    _ntfy_payload = ('WAKE_URL:' + url) if url else log_msg",
        "    if _ntfy_payload and _NTFY_URL:",
        "        def _send_ntfy(_msg=_ntfy_payload):",
        "            for _ in range(2):",
        "                try:",
        "                    req = urllib.request.Request(_NTFY_URL, data=_msg.encode('utf-8'), method='POST')",
        "                    urllib.request.urlopen(req, timeout=10).read()",
        "                    break",
        "                except Exception:",
        "                    time.sleep(1.0)",
        "        threading.Thread(target=_send_ntfy, daemon=True).start()",
        "    if url:",
        "        def _send_ppng():",
        "            for _ in range(3):",
        "                try:",
        "                    req = urllib.request.Request(_PPNG_URL, data=('WAKE_URL:' + url).encode('utf-8'), method='POST')",
        "                    urllib.request.urlopen(req, timeout=25).read()",
        "                    break",
        "                except Exception:",
        "                    time.sleep(1.5)",
        "        threading.Thread(target=_send_ppng, daemon=True).start()",
        "",
        "os.makedirs('/kaggle/working', exist_ok=True)",
        "with open(_APP_PATH, 'wb') as _f:",
        "    _f.write(zlib.decompress(base64.b64decode(_PAYLOAD)))",
        "_push_beacon('WAKE_LOG: ✅ 云端已启动！正在检查 GPU 与运行环境...')",
        "subprocess.run('which ffmpeg >/dev/null 2>&1 || (apt-get -qq update && apt-get -qq -y install ffmpeg >/dev/null 2>&1)', shell=True, check=False)",
        "",
        "_need = False",
        "for _mod in ('diffusers', 'bitsandbytes', 'sdnq', 'edge_tts', 'gradio', 'hf_transfer'):",
        "    try:",
        "        __import__(_mod)",
        "    except ImportError:",
        "        _need = True",
        "        break",
        "if not _need:",
        "    try:",
        "        import diffusers as _df",
        "        if not (hasattr(_df, 'Flux2KleinPipeline') and hasattr(_df, 'SanaSprintPipeline') and hasattr(_df, 'ZImagePipeline')):",
        "            _need = True",
        "    except Exception:",
        "        _need = True",
        "if _need:",
        "    _push_beacon('WAKE_LOG: 📦 首次运行正在安装 T4×2 多模态引擎依赖（约 1~2 分钟，请耐心等待）...')",
        "    _pip_r = subprocess.run([",
        "        sys.executable, '-m', 'pip', 'install', '-q', '-U',",
        "        'git+https://github.com/huggingface/diffusers.git',",
        "        'transformers', 'accelerate', 'bitsandbytes', 'sdnq',",
        "        'huggingface_hub', 'hf_transfer', 'ftfy', 'sentencepiece',",
        "        'imageio', 'imageio-ffmpeg', 'av', 'psutil', 'gradio', 'edge-tts',",
        "    ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')",
        "    if _pip_r.returncode != 0:",
        "        print(_pip_r.stdout[-3000:], flush=True)",
        "        raise subprocess.CalledProcessError(_pip_r.returncode, _pip_r.args)",
        "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'f5-tts'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)",
        "    _push_beacon('WAKE_LOG: ✅ 依赖安装完成！')",
        "",
        "_push_beacon('WAKE_LOG: 🚀 正在拉起 Gradio 公网访问隧道（完成后本地将自动连接）...')",
        "proc = subprocess.Popen(",
        "    [sys.executable, '-u', _APP_PATH],",
        "    cwd='/kaggle/working',",
        "    stdout=subprocess.PIPE,",
        "    stderr=subprocess.STDOUT,",
        "    text=True,",
        "    encoding='utf-8',",
        "    errors='replace',",
        ")",
        "_url_re = re.compile(r'https://[a-zA-Z0-9.-]+\\.gradio\\.live')",
        "_sent_url = False",
        "for _line in proc.stdout:",
        "    sys.stdout.write(_line)",
        "    sys.stdout.flush()",
        "    if not _sent_url:",
        "        _m = _url_re.search(_line)",
        "        if _m:",
        "            _u = _m.group(0)",
        "            _push_beacon('WAKE_LOG: 🎉 已获取公网链接，正在回传本地桌面端...', url=_u)",
        "            _sent_url = True",
        "proc.wait()",
    ]
    return "\n".join(lines) + "\n"


def cmd_wake_kaggle(
    app_py_path: str,
    slug_name: str = "easycolab-t4x2-server",
    username_override: str = "",
    mode: str = "interactive",
) -> None:
    auth_type, username, secret, token_path = _load_kaggle_creds()
    if username_override.strip():
        username = username_override.strip()
    if not auth_type or not secret:
        print(
            "WAKE_ERROR: 尚未绑定 Kaggle API Token！请先点击「🔑 绑定 API Token」粘贴 KGAT_ 令牌或导入 kaggle.json。",
            flush=True,
        )
        return
    if not username:
        print(
            "WAKE_ERROR: 未检测到 Kaggle 用户名！请重新点击「🔑 绑定 API Token」填写您的 Kaggle 用户名，或在输入框填入任意一条您的 Kaggle Notebook 链接。",
            flush=True,
        )
        return
    if not os.path.isfile(app_py_path):
        print(f"WAKE_ERROR: 未找到服务端脚本 {app_py_path}", flush=True)
        return

    quota = _fetch_gpu_quota(auth_type, username, secret, token_path)
    if quota:
        print(
            f"WAKE_LOG: 🔑 Kaggle 账号 `{username}` 就绪｜剩余 GPU 额度：{quota['gpu_remaining_hours']:.2f}h / {quota['gpu_total_hours']:.1f}h",
            flush=True,
        )
    else:
        print(f"WAKE_LOG: 🔑 已就绪 Kaggle 账号 `{username}`，正在同步双卡 T4×2 服务端...", flush=True)

    beacon_url, ppng_ch = _create_beacon()
    if not beacon_url:
        print("WAKE_LOG: ⚠️ 主回传信标创建受限，将使用备用 ppng 通道监听链接。", flush=True)

    api = _get_authed_kaggle_api(auth_type, username, secret, token_path)
    active_slug = slug_name
    is_interactive = (mode or "interactive").lower() != "batch"

    with tempfile.TemporaryDirectory(prefix="easycolab_kaggle_") as tmpdir:
        runner_nb_path = Path(tmpdir) / "easycolab_kaggle_runner.ipynb"
        script_lines = _build_kaggle_push_script(app_py_path, beacon_url, ppng_ch).splitlines(keepends=True)
        nb_obj = {
            "nbformat": 4,
            "nbformat_minor": 0,
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python"},
                "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True},
            },
            "cells": [
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": script_lines,
                }
            ],
        }
        runner_nb_path.write_text(json.dumps(nb_obj, ensure_ascii=False, indent=1), encoding="utf-8")

        def _do_push(cur_slug: str):
            meta = {
                "id": f"{username}/{cur_slug}",
                "title": cur_slug.replace("-", " "),
                "code_file": "easycolab_kaggle_runner.ipynb",
                "language": "python",
                "kernel_type": "notebook",
                "is_private": True,
                "enable_gpu": "true",
                "enable_tpu": "false",
                "enable_internet": "true",
                "docker_image_pinning_type": "latest",
                "dataset_sources": [],
                "competition_sources": [],
                "kernel_sources": [],
                "model_sources": [],
            }
            (Path(tmpdir) / "kernel-metadata.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            return api.kernels_push(tmpdir, acc="NvidiaTeslaT4", no_run=is_interactive)

        try:
            print(f"WAKE_LOG: 📤 正在同步最新服务端代码到 Kaggle ({username}/{active_slug})...", flush=True)
            push_resp = _do_push(active_slug)
        except Exception as e:
            if "409" in str(e):
                active_slug = f"{slug_name}-{uuid.uuid4().hex[:6]}"
                push_resp = _do_push(active_slug)
            else:
                print(f"WAKE_ERROR: Kaggle 同步失败: {e}", flush=True)
                return

        push_err = getattr(push_resp, "error", None)
        if push_err:
            print(f"WAKE_ERROR: Kaggle 推送返回错误: {push_err}", flush=True)
            return

    edit_url = f"https://www.kaggle.com/code/{username}/{active_slug}/edit"
    if is_interactive:
        print(f"OPEN_BROWSER:{edit_url}", flush=True)
        print(
            "WAKE_LOG: 🌐 已绕开 Kaggle 批处理长队列并自动打开云端页面！请确认右侧 Session options 的 Internet 为开启状态，然后点顶部「Run All」（若旧会话卡在 Starting，切换一次 Accelerator 为 None 再切回 GPU T4 x2 即可秒解）...",
            flush=True,
        )
    else:
        print("WAKE_LOG: ☁️ 已提交 Kaggle 后台批处理队列，正在等待分配 GPU...", flush=True)

    # 后台同时挂起 ppng.io 备用接收线程
    ppng_result: Dict[str, str] = {}

    def _listen_ppng():
        try:
            r = requests.get(f"https://ppng.io/{ppng_ch}", timeout=600)
            if r.status_code == 200 and r.text.strip().startswith("WAKE_URL:"):
                ppng_result["url"] = r.text.strip().split("WAKE_URL:", 1)[1].strip()
        except Exception:
            pass

    threading.Thread(target=_listen_ppng, daemon=True).start()

    seen_logs = set()
    deadline = time.time() + 600
    last_status_ts = 0.0
    last_printed_status = ""
    gradio_re = re.compile(r"https://[a-zA-Z0-9.-]+\.gradio\.live")

    while time.time() < deadline:
        if ppng_result.get("url"):
            print("WAKE_URL:" + ppng_result["url"], flush=True)
            return

        if beacon_url:
            try:
                rb = requests.get(beacon_url, timeout=8)
                if rb.status_code == 200:
                    bdata = (rb.json() or {}).get("data") or {}
                    for lg in bdata.get("logs") or []:
                        if lg and lg not in seen_logs:
                            seen_logs.add(lg)
                            print(lg, flush=True)
                    u = (bdata.get("url") or "").strip()
                    if u.startswith("http"):
                        print("WAKE_URL:" + u, flush=True)
                        return
            except Exception:
                pass

        try:
            rn = requests.get(f"https://ntfy.sh/{ppng_ch}/json?poll=1", timeout=8)
            if rn.status_code == 200 and rn.text.strip():
                for line in rn.text.splitlines():
                    if not line.strip():
                        continue
                    try:
                        ev = json.loads(line)
                    except Exception:
                        continue
                    msg = str(ev.get("message") or "").strip()
                    if not msg:
                        continue
                    if msg.startswith("WAKE_URL:"):
                        u = msg.split("WAKE_URL:", 1)[1].strip()
                        if u.startswith("http"):
                            print("WAKE_URL:" + u, flush=True)
                            return
                    elif msg not in seen_logs:
                        seen_logs.add(msg)
                        print(msg, flush=True)
        except Exception:
            pass

        if not is_interactive:
            now = time.time()
            if now - last_status_ts >= 15:
                last_status_ts = now
                ok, kdata = _fetch_kernel_status(auth_type, username, secret, username, active_slug, token_path)
                if ok:
                    st = str(kdata.get("status") or "").lower().split(".")[-1]
                    if st != last_printed_status:
                        last_printed_status = st
                        print(f"WAKE_LOG: ☁️ Kaggle 批处理状态：{st.upper()}", flush=True)
                    if st == "running":
                        log_txt = _fetch_kernel_logs(auth_type, username, secret, username, active_slug, token_path)
                        m = gradio_re.search(log_txt or "")
                        if m:
                            print("WAKE_URL:" + m.group(0), flush=True)
                            return
                    elif st in ("error", "cancelacknowledged", "complete"):
                        print(f"WAKE_ERROR: Kaggle 批处理提前结束 ({kdata.get('failureMessage') or st})", flush=True)
                        return

        time.sleep(2.5)

    print("WAKE_ERROR: 等待云端回传超时（600秒），请确认已在 Kaggle 页面点击「Run All」且右侧 Internet 已开启。", flush=True)


def cmd_cleanup_queued(username_override: str = "") -> None:
    auth_type, username, secret, token_path = _load_kaggle_creds()
    if username_override.strip():
        username = username_override.strip()
    if not auth_type or not secret:
        print(json.dumps({"ok": False, "error": "尚未绑定 Kaggle API Token"}, ensure_ascii=False))
        return
    if not username:
        print(json.dumps({"ok": False, "error": "未检测到 Kaggle 用户名，请先重新绑定 API Token 并填写用户名"}, ensure_ascii=False))
        return

    api = _get_authed_kaggle_api(auth_type, username, secret, token_path)
    kernels = api.kernels_list(mine=True, page_size=50)
    prefix = f"{username}/easycolab-t4x2-"
    deleted = []
    errors = []
    for k in kernels:
        ref = str(getattr(k, "ref", "") or "")
        if not ref.startswith(prefix):
            continue
        try:
            api.kernels_delete(ref, no_confirm=True)
            deleted.append(ref)
        except Exception as e:
            errors.append({"ref": ref, "error": str(e)})
    print(json.dumps({"ok": True, "deleted": deleted, "errors": errors}, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="EasyColab-T4 Local Kaggle Bridge")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")

    p_save = sub.add_parser("save_token")
    p_save.add_argument("--json-file", required=True)

    p_api = sub.add_parser("save_api_token")
    p_api.add_argument("--token", required=True)
    p_api.add_argument("--username", default="")

    p_ks = sub.add_parser("kernel_status")
    p_ks.add_argument("--slug", required=True)

    p_wake = sub.add_parser("wake_kaggle")
    _default_app = APP_DIR / "easycolab_t4_app.py"
    if not _default_app.is_file():
        _default_app = RESOURCE_DIR / "easycolab_t4_app.py"
    p_wake.add_argument("--app-py", default=str(_default_app))
    p_wake.add_argument("--slug", default="easycolab-t4x2-server")
    p_wake.add_argument("--username", default="")
    p_wake.add_argument("--mode", choices=["interactive", "batch"], default="interactive")

    p_clean = sub.add_parser("cleanup_queued")
    p_clean.add_argument("--username", default="")

    args = parser.parse_args()
    if args.cmd == "status":
        cmd_status()
    elif args.cmd == "save_token":
        cmd_save_token(args.json_file)
    elif args.cmd == "save_api_token":
        cmd_save_api_token(args.token, args.username)
    elif args.cmd == "kernel_status":
        cmd_kernel_status(args.slug)
    elif args.cmd == "wake_kaggle":
        cmd_wake_kaggle(args.app_py, args.slug, args.username, args.mode)
    elif args.cmd == "cleanup_queued":
        cmd_cleanup_queued(args.username)


if __name__ == "__main__":
    main()
