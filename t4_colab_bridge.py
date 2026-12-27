#!/usr/bin/env python3
"""
EasyColab-T4 Local Headless Colab Bridge
复用本地 ~/.config/colab-cli/token.json，支持：
  - auth_status : 查询当前绑定 Google 账号、CU 余额与活跃实例
  - auth_url    : 生成 Google OAuth2 授权链接（支持换号/新绑定）
  - auth_code   : 提交授权码并保存 token.json
  - wake_t4     : 一键分配免费 T4 GPU、上传 easycolab_t4_app.py、安装依赖并拉起 Gradio 公网隧道
  - stop_all    : 一键释放所有活跃 Colab 实例
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.request
import uuid
from importlib import resources

if os.name == "nt":
    _dll_dir = os.path.join(sys.base_prefix, "DLLs")
    if os.path.isdir(_dll_dir):
        try:
            os.add_dll_directory(_dll_dir)
        except Exception:
            pass
        os.environ["PATH"] = _dll_dir + os.pathsep + os.environ.get("PATH", "")

import requests
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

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

from colab_cli.auth import (
    KEYRING_SERVICE_NAME,
    KEYRING_USERNAME,
    LEGACY_TOKEN_PATH,
    PUBLIC_SCOPES,
    REMOTE_REDIRECT_URI,
    get_credentials,
)
from colab_cli.client import Accelerator, Shape, Variant
from colab_cli.common import state
from colab_cli.contents import ContentsClient
from colab_cli.runtime import ColabRuntime
from colab_cli.state import SessionState

TOKEN_CONFIG_PATH = LEGACY_TOKEN_PATH

# colab_cli 的本地 session store 默认落在 ~/.config/colab-cli/sessions.json，
# 它用 filelock 创建的 .lock 文件权限是 owner-only，从受限令牌启动时会抛
# [WinError 5]，直接打断整个唤醒流程。把状态目录与多账号凭据挪到项目内可写位置。
if getattr(sys, "frozen", False):
    _STATE_DIR = os.path.join(os.path.expanduser("~"), "Videos", "EasyColab_T4", ".colab_state")
else:
    _STATE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".colab_state")
_ACCOUNTS_DIR = os.path.join(_STATE_DIR, "accounts")
PKCE_VERIFIER_PATH = os.path.join(_STATE_DIR, "pkce_verifier.txt")
try:
    os.makedirs(_ACCOUNTS_DIR, exist_ok=True)
    state.config_path = os.path.join(_STATE_DIR, "sessions.json")
except Exception:
    pass


def _safe_store_add(session) -> None:
    """本地 session 记录失败不该阻断唤醒（云端实例才是关键）。"""
    try:
        state.store.add(session)
    except Exception as e:
        print(f"WAKE_LOG: ⚠️ 本地 session 记录失败（忽略）：{e}", flush=True)


def _safe_prune(name: str) -> None:
    try:
        state.prune_session(name)
    except Exception as e:
        print(f"WAKE_LOG: ⚠️ 本地 session 清理失败（忽略）：{e}", flush=True)


def _load_client_config() -> dict:
    cfg_path = os.path.expanduser("~/.colab-cli-oauth-config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            return json.load(f)
    res = resources.files("colab_cli").joinpath("oauth_config.json")
    return json.loads(res.read_text(encoding="utf-8"))


def _account_file_for(email: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9._@-]", "_", email.strip().lower())
    return os.path.join(_ACCOUNTS_DIR, f"{safe}.json")


def _write_active_creds(creds_json: str) -> None:
    """将新账号凭据写入 OS Keyring（先删旧再写，避免覆盖失败或回退旧号）并清理旧会话。"""
    kr_ok = False
    kr_err = ""
    try:
        import keyring

        try:
            keyring.delete_password(KEYRING_SERVICE_NAME, KEYRING_USERNAME)
        except Exception:
            pass
        keyring.set_password(KEYRING_SERVICE_NAME, KEYRING_USERNAME, creds_json)
        kr_ok = True
    except Exception as e:
        kr_err = str(e)

    file_ok = False
    try:
        os.makedirs(os.path.dirname(TOKEN_CONFIG_PATH), exist_ok=True)
        with open(TOKEN_CONFIG_PATH, "w", encoding="utf-8") as f:
            f.write(creds_json)
        file_ok = True
    except Exception:
        pass

    if not kr_ok and not file_ok:
        raise RuntimeError(f"无法写入 Google 凭据（Keyring: {kr_err}）")

    # 切换账号时清空本地旧账号的 sessions.json，避免误连到旧账号实例
    try:
        sess_path = os.path.join(_STATE_DIR, "sessions.json")
        if os.path.exists(sess_path):
            os.remove(sess_path)
    except Exception:
        pass

    state._client = None
    state._sessions = None


def _get_active_creds():
    """优先读 OS Keyring（与 colab_cli 保持完全一致），再回退 legacy token.json。"""
    try:
        import keyring

        kr_json = keyring.get_password(KEYRING_SERVICE_NAME, KEYRING_USERNAME)
        if kr_json:
            creds = Credentials.from_authorized_user_info(json.loads(kr_json), PUBLIC_SCOPES)
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
                try:
                    keyring.set_password(KEYRING_SERVICE_NAME, KEYRING_USERNAME, creds.to_json())
                except Exception:
                    pass
            if creds and creds.valid:
                return creds
    except Exception:
        pass

    if os.path.exists(TOKEN_CONFIG_PATH):
        try:
            creds = Credentials.from_authorized_user_file(TOKEN_CONFIG_PATH, PUBLIC_SCOPES)
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
                try:
                    with open(TOKEN_CONFIG_PATH, "w", encoding="utf-8") as f:
                        f.write(creds.to_json())
                except Exception:
                    pass
            if creds and creds.valid:
                return creds
        except Exception:
            pass
    return None


def _has_valid_token() -> bool:
    return _get_active_creds() is not None


def _get_email_for_creds(creds) -> str:
    if not creds:
        return ""
    try:
        r = requests.get(
            "https://www.googleapis.com/oauth2/v3/userinfo",
            headers={"Authorization": f"Bearer {creds.token}"},
            timeout=8,
        )
        if r.status_code == 200:
            return (r.json().get("email") or "").strip()
    except Exception:
        pass
    return ""


def _get_account_email() -> str:
    creds = _get_active_creds()
    email = _get_email_for_creds(creds)
    # 顺手把当前有效账号归档到本地多账号库，方便日后一键秒切
    if email and creds:
        try:
            os.makedirs(_ACCOUNTS_DIR, exist_ok=True)
            acc_p = _account_file_for(email)
            if not os.path.exists(acc_p):
                with open(acc_p, "w", encoding="utf-8") as f:
                    f.write(creds.to_json())
        except Exception:
            pass
    return email


def _safe_sync_sessions():
    try:
        return state.sync_sessions()
    except Exception:
        return {}, []


def _remote_assignments():
    """直接问 Colab 服务器当前账号的分配列表。

    state.sync_sessions() 只反映本地 sessions.json，实例释放后本地会被 prune，
    但云端可能仍占用配额 —— 此时再 assign 会收到 "Precondition Failed"。
    """
    try:
        return list(state.client.list_assignments())
    except Exception:
        return []


def cmd_auth_status():
    if not _has_valid_token():
        print(json.dumps({"ok": True, "logged_in": False, "email": "", "paid_balance": 0.0, "sessions": []}))
        return
    try:
        info = state.client.get_consumption_user_info()
        _, assignments = _safe_sync_sessions()
        sess = [
            {
                "endpoint": a.endpoint,
                "accelerator": a.accelerator.value,
                "variant": a.variant.name,
            }
            for a in assignments
        ]
        print(
            json.dumps(
                {
                    "ok": True,
                    "logged_in": True,
                    "email": _get_account_email(),
                    "paid_balance": round(float(info.paid_compute_units_balance), 2),
                    "burn_rate_hourly": round(float(info.consumption_rate_hourly), 2),
                    "active_assignments": int(info.assignments_count),
                    "sessions": sess,
                }
            )
        )
    except Exception as e:
        print(json.dumps({"ok": False, "logged_in": True, "email": _get_account_email(), "error": str(e)}))


def cmd_auth_url():
    cfg = _load_client_config()
    flow = InstalledAppFlow.from_client_config(cfg, scopes=PUBLIC_SCOPES, redirect_uri=REMOTE_REDIRECT_URI)
    # 必须传 token_usage="remote" 才兼容 sdk.cloud.google.com/applicationdefaultauthcode.html，
    # 且传 prompt="select_account consent" 强制弹出换号选择页并签发新的 refresh_token。
    auth_url, _ = flow.authorization_url(
        access_type="offline",
        prompt="select_account consent",
        token_usage="remote",
    )
    os.makedirs(os.path.dirname(PKCE_VERIFIER_PATH), exist_ok=True)
    with open(PKCE_VERIFIER_PATH, "w", encoding="utf-8") as f:
        f.write(getattr(flow, "code_verifier", "") or "")
    print(json.dumps({"ok": True, "url": auth_url}))


def cmd_auth_code(code: str):
    try:
        cfg = _load_client_config()
        flow = InstalledAppFlow.from_client_config(cfg, scopes=PUBLIC_SCOPES, redirect_uri=REMOTE_REDIRECT_URI)
        if os.path.exists(PKCE_VERIFIER_PATH):
            with open(PKCE_VERIFIER_PATH, "r", encoding="utf-8") as f:
                v = f.read().strip()
                if v:
                    flow.code_verifier = v
        flow.fetch_token(code=code.strip())
        creds = flow.credentials
        creds_json = creds.to_json()
        _write_active_creds(creds_json)
        email = _get_email_for_creds(creds)
        if email:
            os.makedirs(_ACCOUNTS_DIR, exist_ok=True)
            with open(_account_file_for(email), "w", encoding="utf-8") as f:
                f.write(creds_json)
        print(json.dumps({"ok": True, "email": email}, ensure_ascii=False))
    except Exception as e:
        print(f"WAKE_ERROR: 换号授权失败：{e}", flush=True)
        sys.exit(1)


def cmd_list_accounts():
    cur_email = _get_account_email()
    accounts = []
    if os.path.isdir(_ACCOUNTS_DIR):
        for fn in sorted(os.listdir(_ACCOUNTS_DIR)):
            if fn.endswith(".json"):
                accounts.append(fn[:-5])
    if cur_email and cur_email.lower() not in [a.lower() for a in accounts]:
        accounts.insert(0, cur_email)
    print(json.dumps({"ok": True, "current": cur_email, "accounts": accounts}, ensure_ascii=False))


def cmd_switch_account(email: str):
    try:
        acc_p = _account_file_for(email)
        if not os.path.isfile(acc_p):
            print(f"WAKE_ERROR: 未找到已保存账号 {email}，请先点击授权新账号。", flush=True)
            sys.exit(1)
        with open(acc_p, "r", encoding="utf-8") as f:
            creds_json = f.read()
        creds = Credentials.from_authorized_user_info(json.loads(creds_json), PUBLIC_SCOPES)
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
            creds_json = creds.to_json()
            with open(acc_p, "w", encoding="utf-8") as f:
                f.write(creds_json)
        _write_active_creds(creds_json)
        print(json.dumps({"ok": True, "email": _get_email_for_creds(creds) or email}, ensure_ascii=False))
    except Exception as e:
        print(f"WAKE_ERROR: 切换账号失败：{e}", flush=True)
        sys.exit(1)


def cmd_logout():
    try:
        import keyring

        try:
            keyring.delete_password(KEYRING_SERVICE_NAME, KEYRING_USERNAME)
        except Exception:
            pass
    except Exception:
        pass
    for p in (TOKEN_CONFIG_PATH, os.path.join(_STATE_DIR, "sessions.json")):
        try:
            if os.path.exists(p):
                os.remove(p)
        except Exception:
            pass
    print(json.dumps({"ok": True}))


def _wait_for_runtime_ready(session: SessionState, timeout_s: int = 45) -> bool:
    deadline = time.time() + timeout_s
    headers = {"X-Colab-Runtime-Proxy-Token": session.token}
    url = session.url.rstrip("/") + "/api/kernels"
    while time.time() < deadline:
        try:
            r = requests.get(url, headers=headers, timeout=6)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(2.0)
    return False


def cmd_wake_t4(app_py_path: str):
    if not _has_valid_token():
        print("WAKE_ERROR: 尚未绑定 Google 账号，请先点击左侧「绑定 / 换号」。", flush=True)
        return
    if not os.path.isfile(app_py_path):
        print(f"WAKE_ERROR: 未找到服务端脚本 {app_py_path}", flush=True)
        return

    try:
        print("WAKE_LOG: 🔍 正在检查账号下已有的 Colab 实例...", flush=True)
        local_sessions, assignments = _safe_sync_sessions()
        remote = _remote_assignments()
        if remote:
            print(
                f"WAKE_LOG: ☁️ 云端已有 {len(remote)} 个分配: "
                + ", ".join(f"{a.accelerator.value}@{a.endpoint}" for a in remote),
                flush=True,
            )
        target_session = local_sessions.get("easycolab_t4") or (
            list(local_sessions.values())[0] if local_sessions else None
        )

        if not target_session and remote:
            # 本地 session 已被 prune，但云端实例仍占着配额 —— 优先复用它，
            # 否则重复 assign 会直接收到 Precondition Failed。
            t4_list = [a for a in remote if (a.accelerator.value or "").upper() == "T4"]
            for a in t4_list:
                cand = SessionState(
                    name="easycolab_t4",
                    token=a.runtime_proxy_info.token,
                    url=a.runtime_proxy_info.url,
                    endpoint=a.endpoint,
                    token_expires_at=a.runtime_proxy_info.expires_at(),
                    variant=Variant.GPU.value,
                    accelerator=a.accelerator.value,
                    machine_shape=Shape.HIGH_RAM.name if a.machine_shape == Shape.HIGH_RAM else Shape.STANDARD.name,
                )
                if _wait_for_runtime_ready(cand, timeout_s=12):
                    print(f"WAKE_LOG: ♻️ 复用云端已有 T4 实例 {a.endpoint}...", flush=True)
                    target_session = cand
                    _safe_store_add(target_session)
                    break
                # 云端这个 T4 已失效，先释放再重新申请
                print(f"WAKE_LOG: ⚠️ 云端 T4 {a.endpoint} 已失效，正在释放...", flush=True)
                try:
                    state.client.unassign(a.endpoint)
                except Exception:
                    pass
            remote = _remote_assignments()

        if not target_session and remote:
            # 云端还有非 T4 的分配（CPU/L4 等），会挡住免费 T4 申请
            a = remote[0]
            print(f"WAKE_LOG: 🔄 正在释放旧实例 ({a.accelerator.value}) 并切换为免费 T4...", flush=True)
            try:
                state.client.unassign(a.endpoint)
            except Exception:
                pass
            _safe_prune(a.endpoint)

        if target_session:
            cur_acc = (target_session.accelerator or "").strip().upper()
            if cur_acc != "T4":
                print(f"WAKE_LOG: 🔄 正在释放旧实例 ({cur_acc or 'CPU'}) 并切换为免费 T4...", flush=True)
                try:
                    state.client.unassign(target_session.endpoint)
                except Exception:
                    pass
                _safe_prune(target_session.name)
                target_session = None
            elif not _wait_for_runtime_ready(target_session, timeout_s=12):
                print("WAKE_LOG: ⚠️ 旧实例已失效，正在清理并重新分配 T4...", flush=True)
                try:
                    state.client.unassign(target_session.endpoint)
                except Exception:
                    pass
                _safe_prune(target_session.name)
                target_session = None

        if not target_session:
            print("WAKE_LOG: 🚀 正在向 Google Colab 申请分配免费 T4 GPU 实例...", flush=True)
            try:
                res = state.client.assign(uuid.uuid4(), variant=Variant.GPU, accelerator=Accelerator.T4, shape=None)
            except Exception as assign_err:
                # 云端仍有未释放的分配时会返回 Precondition Failed：先释放再重试一次
                print(f"WAKE_LOG: ⚠️ 首次申请失败：{assign_err}", flush=True)
                for a in _remote_assignments():
                    print(f"WAKE_LOG: 🧹 释放占用中的实例 {a.accelerator.value}@{a.endpoint}...", flush=True)
                    try:
                        state.client.unassign(a.endpoint)
                    except Exception:
                        pass
                time.sleep(3.0)
                res = state.client.assign(uuid.uuid4(), variant=Variant.GPU, accelerator=Accelerator.T4, shape=None)
            target_session = SessionState(
                name="easycolab_t4",
                token=res.runtime_proxy_info.token,
                url=res.runtime_proxy_info.url,
                endpoint=res.endpoint,
                token_expires_at=res.runtime_proxy_info.expires_at(),
                variant=Variant.GPU.value,
                accelerator=Accelerator.T4.value,
                machine_shape=Shape.STANDARD.name,
            )
            _safe_store_add(target_session)
            print("WAKE_LOG: ✅ 成功分配 T4 云端虚拟机！正在等待容器内核就绪...", flush=True)
            _wait_for_runtime_ready(target_session, timeout_s=45)

        print("WAKE_LOG: 📤 正在同步 EasyColab v2 云端多模块引擎包...", flush=True)
        _root_cand = Path(app_py_path).resolve().parent if app_py_path else Path(__file__).resolve().parent
        if str(_root_cand) not in sys.path:
            sys.path.insert(0, str(_root_cand))
        from easycolab.providers.bundler import build_package_bundle

        bundle_b64, bundle_sha = build_package_bundle(_root_cand)

        print("WAKE_LOG: ⚙️ 正在云端展开 v2 引擎、检查依赖并启动 HTTP+SSE 隧道（首次约需 1~2 分钟）...", flush=True)
        boot_code = (
            f"_BUNDLE_B64 = {bundle_b64!r}\n"
            f"_BUNDLE_SHA = {bundle_sha!r}\n"
            r"""
import base64, json, os, re, sys, time, zlib, subprocess

_WS = "/content"
os.makedirs(_WS, exist_ok=True)
_sha_file = os.path.join(_WS, ".ec_bundle_sha")
_need_extract = (not os.path.isfile(_sha_file)) or (open(_sha_file, "r", encoding="utf-8").read().strip() != _BUNDLE_SHA)
if _need_extract:
    _files = json.loads(zlib.decompress(base64.b64decode(_BUNDLE_B64)).decode("utf-8"))
    for _rel, _txt in _files.items():
        _dst = os.path.join(_WS, _rel)
        os.makedirs(os.path.dirname(_dst), exist_ok=True)
        with open(_dst, "w", encoding="utf-8") as _f:
            _f.write(_txt)
    with open(_sha_file, "w", encoding="utf-8") as _sf:
        _sf.write(_BUNDLE_SHA)

subprocess.run(["apt-get", "-qq", "-y", "install", "ffmpeg"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)

need_install = False
for mod in ("diffusers", "bitsandbytes", "sdnq", "edge_tts", "gradio", "hf_transfer"):
    try:
        __import__(mod)
    except ImportError:
        need_install = True
        break
if not need_install:
    try:
        import diffusers as _df
        if not (hasattr(_df, "Flux2KleinPipeline") and hasattr(_df, "SanaSprintPipeline") and hasattr(_df, "ZImagePipeline")):
            need_install = True
    except Exception:
        need_install = True

if need_install:
    print("WAKE_LOG: 📦 正在安装 diffusers>=0.41 / bitsandbytes / sdnq / edge-tts / gradio...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-U",
         "git+https://github.com/huggingface/diffusers.git",
         "transformers", "accelerate", "bitsandbytes", "sdnq",
         "huggingface_hub", "hf_transfer", "ftfy", "sentencepiece",
         "imageio", "imageio-ffmpeg", "av", "psutil", "gradio", "edge-tts"],
        check=True,
    )
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "f5-tts"], check=False)

subprocess.run(["pkill", "-f", "easycolab_t4_app.py"], check=False)
time.sleep(1)
log_path = "/content/easycolab_t4.log"
if os.path.exists(log_path):
    os.remove(log_path)

_env = os.environ.copy()
_env["EASYCOLAB_WITH_GRADIO"] = "0"
_env["EASYCOLAB_GRADIO_TUNNEL"] = "1"
with open(log_path, "w") as out_f:
    subprocess.Popen([sys.executable, "-u", "/content/easycolab_t4_app.py"], cwd="/content", env=_env, stdout=out_f, stderr=subprocess.STDOUT)

url_re = re.compile(r"https://[a-zA-Z0-9.-]+\.gradio\.live")
found_url = None
for _ in range(90):
    time.sleep(2)
    if os.path.exists(log_path):
        txt = open(log_path, "r", errors="replace").read()
        m = url_re.search(txt)
        if m:
            found_url = m.group(0)
            break

if found_url:
    print("WAKE_URL:" + found_url, flush=True)
else:
    tail = open(log_path, "r", errors="replace").read()[-600:] if os.path.exists(log_path) else "no log"
    print("WAKE_ERROR: 启动超时，日志尾部: " + tail, flush=True)
"""
        )
        rt = ColabRuntime(
            target_session.url,
            target_session.token,
            kernel_id=target_session.kernel_id,
            on_kernel_started=lambda kid: (setattr(target_session, "kernel_id", kid), _safe_store_add(target_session)),
        )
        try:
            outputs = rt.execute_code(boot_code, allow_stdin=False, timeout=900)
        finally:
            try:
                rt.stop(shutdown_kernel=False)
            except Exception:
                pass

        for out in outputs or []:
            if out.get("output_type") == "stream":
                for line in out.get("text", "").splitlines():
                    print(line, flush=True)
            elif out.get("output_type") == "error":
                print("WAKE_ERROR: " + out.get("evalue", "Execution error"), flush=True)
    except Exception as e:
        print(f"WAKE_ERROR: {e}", flush=True)


def cmd_stop_all():
    try:
        local_sessions, assignments = _safe_sync_sessions()
        stopped = 0
        for s in list(local_sessions.values()):
            try:
                state.client.unassign(s.endpoint)
                stopped += 1
            except Exception:
                pass
            state.store.remove(s.name)
        for a in assignments:
            try:
                state.client.unassign(a.endpoint)
                stopped += 1
            except Exception:
                pass
        print(json.dumps({"ok": True, "stopped": stopped}))
    except Exception as e:
        print(json.dumps({"ok": False, "error": str(e)}))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("auth_status")
    sub.add_parser("auth_url")
    p_code = sub.add_parser("auth_code")
    p_code.add_argument("code")
    sub.add_parser("list_accounts")
    p_sw = sub.add_parser("switch_account")
    p_sw.add_argument("email")
    sub.add_parser("logout")
    p_wake = sub.add_parser("wake_t4")
    _res_dir = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    p_wake.add_argument(
        "--app-py",
        default=os.path.join(_res_dir, "easycolab_t4_app.py"),
    )
    sub.add_parser("stop_all")
    args = parser.parse_args()

    if args.cmd == "auth_status":
        cmd_auth_status()
    elif args.cmd == "auth_url":
        cmd_auth_url()
    elif args.cmd == "auth_code":
        cmd_auth_code(args.code)
    elif args.cmd == "list_accounts":
        cmd_list_accounts()
    elif args.cmd == "switch_account":
        cmd_switch_account(args.email)
    elif args.cmd == "logout":
        cmd_logout()
    elif args.cmd == "wake_t4":
        cmd_wake_t4(args.app_py)
    elif args.cmd == "stop_all":
        cmd_stop_all()


if __name__ == "__main__":
    main()
