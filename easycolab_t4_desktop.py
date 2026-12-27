#!/usr/bin/env python3
"""
EasyKaggle-T4 Studio — Google Colab T4 & Kaggle 双卡 T4×2 本地 Windows 桌面工作台 (PySide6)
特性：
  - 支持 Google Colab 免费 T4 (15GB) / Kaggle 免费双卡 T4×2 (30GB 显存 · 31GB 内存 · 30h/周) / 自定义算力节点
  - 本地原生界面直接调用远程 GPU 算力：AI 生图 / AI 视频 / 声音克隆与配音 / 一键音视频合成
  - 生成的所有图片、视频、音频自动下载保存到 %USERPROFILE%/Videos/EasyColab_T4
  - 完整兼容 Python 源码运行与 PyInstaller 打包后的独立 Windows .exe（内置子命令桥接自举）
"""

import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import zlib
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

if os.name == "nt":
    if not getattr(sys, "frozen", False):
        _venv_sp = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv", "Lib", "site-packages")
        if os.path.isdir(_venv_sp):
            if _venv_sp not in sys.path:
                sys.path.insert(0, _venv_sp)
            _cur_pp = os.environ.get("PYTHONPATH", "")
            if _venv_sp not in _cur_pp.split(os.pathsep):
                os.environ["PYTHONPATH"] = (_venv_sp + os.pathsep + _cur_pp) if _cur_pp else _venv_sp
    _dll_dir = os.path.join(sys.base_prefix, "DLLs")
    if os.path.isdir(_dll_dir):
        try:
            os.add_dll_directory(_dll_dir)
        except Exception:
            pass
        os.environ["PATH"] = _dll_dir + os.pathsep + os.environ.get("PATH", "")

# PyInstaller 冻结态子进程自举路由：在导入 PySide6 之前直接分发桥接子命令，启动快且避免递归拉起 GUI
if len(sys.argv) >= 2 and sys.argv[1] in ("--bridge-colab", "--bridge-kaggle"):
    _bridge_mode = sys.argv[1]
    sys.argv = [sys.argv[0]] + sys.argv[2:]
    if _bridge_mode == "--bridge-colab":
        import t4_colab_bridge

        t4_colab_bridge.main()
    else:
        import kaggle_bridge

        kaggle_bridge.main()
    sys.exit(0)

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QFont, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

IS_FROZEN = bool(getattr(sys, "frozen", False))
APP_DIR = Path(sys.executable).resolve().parent if IS_FROZEN else Path(__file__).resolve().parent
RESOURCE_DIR = Path(getattr(sys, "_MEIPASS", APP_DIR))


def _resolve_asset(filename: str) -> Path:
    cand = APP_DIR / filename
    if cand.is_file():
        return cand
    return RESOURCE_DIR / filename


BRIDGE_PY = APP_DIR / "t4_colab_bridge.py"
KAGGLE_BRIDGE_PY = APP_DIR / "kaggle_bridge.py"
SERVER_PY = _resolve_asset("easycolab_t4_app.py")
NOTEBOOK_IPYNB = _resolve_asset("EasyColab_T4_Server.ipynb")
KAGGLE_NOTEBOOK_IPYNB = _resolve_asset("EasyColab_Kaggle_T4x2.ipynb")
MODELSCOPE_NOTEBOOK_IPYNB = _resolve_asset("EasyColab_ModelScope_AMD192G.ipynb")
DEFAULT_KAGGLE_NB_URL = "https://www.kaggle.com/code"
DEFAULT_MODELSCOPE_URL = "https://www.modelscope.cn/my/mynotebook"
DEFAULT_AMD_RADEON_URL = "https://developer.amd.com.cn/radeon/"

IMAGE_MODEL_SPECS: Dict[str, dict] = {
    "flux2_klein": {
        "api_key": "FLUX.2 Klein 4B (Apache-2.0 · 中英文极速旗舰 · 4步)",
        "steps": 4,
        "cfg": 1.0,
        "default_label": "FLUX.2 Klein 4B (Apache-2.0 · 中英文极速旗舰 · 4步)",
    },
    "qwen_image_21": {
        "api_key": "Qwen-Image 2.1 Turbo (7B DiT · 中文海报/排版王者 · 8步)",
        "steps": 8,
        "cfg": 1.0,
        "default_label": "Qwen-Image 2.1 Turbo (7B DiT · 中文海报/排版王者 · 8步)",
    },
    "sana_sprint": {
        "api_key": "SANA-Sprint 1.6B (Apache-2.0 · 2步4秒超快草图)",
        "steps": 2,
        "cfg": 4.5,
        "default_label": "SANA-Sprint 1.6B (Apache-2.0 · 2步4秒超快草图)",
    },
    "realvisxl": {
        "api_key": "RealVisXL V5.0 Lightning (写实摄影极速 · 6步 · T4推荐)",
        "steps": 6,
        "cfg": 1.8,
        "default_label": "RealVisXL V5.0 Lightning (写实摄影极速 · 6步 · T4推荐)",
    },
    "animagine4": {
        "api_key": "Animagine XL 4.0 (二次元/日漫插画 · 25步)",
        "steps": 25,
        "cfg": 5.5,
        "default_label": "Animagine XL 4.0 (二次元/日漫插画 · 25步)",
    },
    "z_image_turbo": {
        "api_key": "Z-Image-Turbo (4-bit · 中英文/海报极强 · 9步 · 较慢)",
        "steps": 9,
        "cfg": 0.0,
        "default_label": "Z-Image-Turbo (4-bit · 中英文/海报极强 · 9步 · 较慢)",
    },
    "flux_schnell": {
        "api_key": "FLUX.1-schnell (4-bit NF4 · 开源旗舰极速 · 4步)",
        "steps": 4,
        "cfg": 0.0,
        "default_label": "FLUX.1-schnell (4-bit NF4 · 开源旗舰极速 · 4步)",
    },
    "flux_dev": {
        "api_key": "FLUX.1-dev (4-bit NF4 · 顶级画质 · 24步 · 需HF Token)",
        "steps": 24,
        "cfg": 3.5,
        "default_label": "FLUX.1-dev (4-bit NF4 · 顶级画质 · 24步 · 需HF Token)",
    },
    "juggernaut_x": {
        "api_key": "Juggernaut X v10 (电影级写实大片 · 28步)",
        "steps": 28,
        "cfg": 5.0,
        "default_label": "Juggernaut X v10 (电影级写实大片 · 28步)",
    },
    "kolors": {
        "api_key": "Kolors 可图 (FP16 · 原生中文/国潮写实 · 25步)",
        "steps": 25,
        "cfg": 5.0,
        "default_label": "Kolors 可图 (FP16 · 原生中文/国潮写实 · 25步)",
    },
}

VIDEO_MODEL_SPECS: Dict[str, dict] = {
    "wan21": {
        "api_key": "Wan2.1-T2V-1.3B (阿里万相 · 中/英文文生视频)",
        "fps": 16,
        "steps": 28,
        "cfg": 5.0,
        "default_label": "Wan2.1-T2V-1.3B (阿里万相 · 中/英文文生视频)",
    },
    "ltx_t2v": {
        "api_key": "LTX-Video 2B (文生视频 · 快速出片)",
        "fps": 24,
        "steps": 28,
        "cfg": 3.0,
        "default_label": "LTX-Video 2B (文生视频 · 快速出片)",
    },
    "ltx_i2v": {
        "api_key": "LTX-Video 2B (首帧图生视频 · I2V)",
        "fps": 24,
        "steps": 28,
        "cfg": 3.0,
        "default_label": "LTX-Video 2B (首帧图生视频 · I2V)",
    },
}

AUDIO_ENGINE_ORDER = ("edge", "f5", "gpt_sovits", "indextts2", "cosyvoice2")

NODE_CAPABILITIES: Dict[str, dict] = {
    "colab": {
        "img_ids": ["flux2_klein", "sana_sprint", "realvisxl", "animagine4", "z_image_turbo", "flux_schnell", "flux_dev", "juggernaut_x"],
        "vid_ids": ["wan21", "ltx_t2v", "ltx_i2v"],
        "aud_ids": ["edge", "f5", "gpt_sovits", "indextts2"],
        "img_hint": "🟢 Colab T4 (15G显存/12.7G内存)：推荐优先用 FLUX.2 Klein 4B / SANA-Sprint / RealVisXL 极速出图（已隐藏超内存的 Kolors 与 Qwen-Image 2.1）",
        "vid_hint": "🟢 Colab T4：已开启 4-bit 文本编码器防爆内存，推荐优先使用 640×384 (33~49 帧)",
        "aud_hint": "🟢 Colab T4：支持 4 款稳跑语音引擎；已隐藏依赖 conda/pynini 的 CosyVoice 2",
    },
    "kaggle": {
        "img_ids": ["flux2_klein", "sana_sprint", "realvisxl", "animagine4", "z_image_turbo", "flux_schnell", "flux_dev", "juggernaut_x", "kolors"],
        "vid_ids": ["wan21", "ltx_t2v", "ltx_i2v"],
        "aud_ids": ["edge", "f5", "gpt_sovits", "indextts2", "cosyvoice2"],
        "img_hint": "🟢 Kaggle 双卡 T4×2 (30G显存/31.3G内存)：FLUX.2 Klein 4B 双卡平衡约 6~10 秒出图，其余 8 款均可稳跑",
        "vid_hint": "🟢 Kaggle 双卡 T4×2：GPU0 负责视频生成，支持全部 3 款模型与 480P 高清",
        "aud_hint": "🟢 Kaggle 双卡 T4×2：全部 5 款语音引擎可用，克隆引擎自动隔离至 GPU1，与生图并行不抢显存",
    },
    "modelscope": {
        "img_ids": ["flux2_klein", "qwen_image_21", "sana_sprint", "realvisxl", "animagine4", "z_image_turbo", "flux_schnell", "juggernaut_x", "kolors"],
        "img_labels": {
            "flux2_klein": "FLUX.2 Klein 4B (满血 BF16 常驻 · 中英文极速 · 4步 · 强烈推荐)",
            "qwen_image_21": "Qwen-Image 2.1 Turbo (满血 BF16 常驻 · 中文海报/排版王者 · 8步)",
            "sana_sprint": "SANA-Sprint 1.6B (满血 BF16 常驻 · 2步4秒极速草图)",
            "realvisxl": "RealVisXL V5.0 Lightning (FP16 常驻极速 · 6步)",
            "animagine4": "Animagine XL 4.0 (FP16 常驻 · 二次元插画 · 25步)",
            "z_image_turbo": "Z-Image-Turbo (满血原版 BF16 常驻 · 中英文/海报 · 9步)",
            "flux_schnell": "FLUX.1-schnell (满血原版 BF16 常驻 · 开源极速 · 4步)",
            "juggernaut_x": "Juggernaut X v10 (FP16 常驻 · 电影级写实 · 28步)",
            "kolors": "Kolors 可图 (FP16 常驻 · 原生中文/国潮 · 25步)",
        },
        "vid_ids": ["wan21", "ltx_t2v", "ltx_i2v"],
        "vid_labels": {
            "wan21": "Wan2.1-T2V-1.3B (满血 BF16 · 中/英文文生视频)",
            "ltx_t2v": "LTX-Video 2B (满血 BF16 · 文生视频)",
            "ltx_i2v": "LTX-Video 2B (满血 BF16 · 首帧图生视频 I2V)",
        },
        "aud_ids": ["edge"],
        "img_hint": "🔴 魔搭 ROCm (192G/200G)：全系满血 BF16 常驻，新增 FLUX.2 Klein 4B / Qwen-Image 2.1 / SANA-Sprint（隐藏需授权的 FLUX.1-dev）",
        "vid_hint": "🔴 魔搭 ROCm：支持全系满血 BF16 视频生成与 I2V（配合 Edge-TTS 与 FFmpeg 一键成片）",
        "aud_hint": "🔴 魔搭 ROCm (Py3.12)：已仅显示稳跑的 Edge-TTS；不兼容 ROCm/Py3.12 的克隆仓库已自动隐藏",
    },
    "amd_radeon": {
        "img_ids": ["flux2_klein", "qwen_image_21", "sana_sprint", "realvisxl", "animagine4", "z_image_turbo", "flux_schnell", "juggernaut_x", "kolors"],
        "img_labels": {
            "flux2_klein": "FLUX.2 Klein 4B (满血 BF16 常驻 · 中英文极速 · 4步 · 强烈推荐)",
            "qwen_image_21": "Qwen-Image 2.1 Turbo (满血 BF16 · 中文海报/排版王者 · 8步)",
            "sana_sprint": "SANA-Sprint 1.6B (满血 BF16 常驻 · 2步4秒极速草图)",
            "realvisxl": "RealVisXL V5.0 Lightning (FP16 常驻极速 · 6步)",
            "animagine4": "Animagine XL 4.0 (FP16 常驻 · 二次元插画 · 25步)",
            "z_image_turbo": "Z-Image-Turbo (满血 BF16 常驻 · 中英文/海报 · 9步)",
            "flux_schnell": "FLUX.1-schnell (满血 BF16 · W7900D 48G 常驻 · 4步)",
            "juggernaut_x": "Juggernaut X v10 (FP16 常驻 · 电影级写实 · 28步)",
            "kolors": "Kolors 可图 (FP16 常驻 · 中文国潮 · 25步)",
        },
        "vid_ids": ["wan21", "ltx_t2v", "ltx_i2v"],
        "vid_labels": {
            "wan21": "Wan2.1-T2V-1.3B (满血 BF16 常驻 · 中/英文文生视频)",
            "ltx_t2v": "LTX-Video 2B (满血 BF16 常驻 · 文生视频)",
            "ltx_i2v": "LTX-Video 2B (满血 BF16 常驻 · 首帧图生视频 I2V)",
        },
        "aud_ids": ["edge"],
        "img_hint": "🔴 AMD Radeon Cloud (W7900D 48G · 55G RAM · ROCm 7.2)：官方 rc-tunnel 直连，新增 FLUX.2 Klein 4B / Qwen-Image 2.1 / SANA-Sprint 满血 BF16",
        "vid_hint": "🔴 AMD Radeon Cloud (48G 显存)：Wan2.1-1.3B 与 LTX-Video 2B 全系满血 BF16 常驻高速出片",
        "aud_hint": "🔴 AMD Radeon Cloud (ROCm 7.2 · Py3.12)：已仅显示稳跑的 Edge-TTS；不兼容的克隆仓库已自动隐藏",
    },
    "custom": {
        "img_ids": ["flux2_klein", "qwen_image_21", "sana_sprint", "realvisxl", "animagine4", "z_image_turbo", "flux_schnell", "flux_dev", "juggernaut_x", "kolors"],
        "vid_ids": ["wan21", "ltx_t2v", "ltx_i2v"],
        "aud_ids": ["edge", "f5", "gpt_sovits", "indextts2", "cosyvoice2"],
        "img_hint": "🖥️ 自定义节点：已显示全部 10 款生图模型（精度与显存策略由远端硬件自动适配）",
        "vid_hint": "🖥️ 自定义节点：已显示全部 3 款视频模式",
        "aud_hint": "🖥️ 自定义节点：已显示全部 5 款语音引擎（需远端已安装对应依赖）",
    },
}

LOCAL_OUT_ROOT = Path(os.path.expanduser("~")) / "Videos" / "EasyColab_T4"
LOCAL_IMG_DIR = LOCAL_OUT_ROOT / "images"
LOCAL_VID_DIR = LOCAL_OUT_ROOT / "videos"
LOCAL_AUD_DIR = LOCAL_OUT_ROOT / "audio"
LOCAL_MUX_DIR = LOCAL_OUT_ROOT / "muxed"
FALLBACK_OUT_ROOT = APP_DIR / "outputs"
SETTINGS_FILE = LOCAL_OUT_ROOT / "settings.json"
FALLBACK_SETTINGS_FILE = APP_DIR / "settings.json"
LOCAL_LOG_FILE = (LOCAL_OUT_ROOT / "logs" / "desktop.log") if IS_FROZEN else (APP_DIR / "logs" / "desktop.log")

for _d in (LOCAL_OUT_ROOT, LOCAL_IMG_DIR, LOCAL_VID_DIR, LOCAL_AUD_DIR, LOCAL_MUX_DIR, FALLBACK_OUT_ROOT, LOCAL_LOG_FILE.parent):
    try:
        _d.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass


def _is_dir_writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".ec_write_test_{os.getpid()}.tmp"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except Exception:
        return False

_SUBPROC_KWARGS: dict = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


def build_bridge_cmd(bridge: str, args: List[str], unbuffered: bool = False) -> List[str]:
    """构建桥接子进程命令：源码模式调用 .py，PyInstaller .exe 模式通过内置自举参数运行。"""
    if IS_FROZEN:
        flag = "--bridge-kaggle" if bridge == "kaggle" else "--bridge-colab"
        return [sys.executable, flag] + list(args)
    script = KAGGLE_BRIDGE_PY if bridge == "kaggle" else BRIDGE_PY
    prefix = [sys.executable, "-u", str(script)] if unbuffered else [sys.executable, str(script)]
    return prefix + list(args)


def _clean_windows_shell_env() -> dict:
    """构造剔除 Python/PySide6 DLL 路径污染的纯净 Windows 环境变量，防止子进程 explorer.exe 触发 0xc0000142。"""
    env = os.environ.copy()
    for k in list(env.keys()):
        ku = k.upper()
        if ku.startswith(("PYTHON", "QT_", "PYSIDE", "VIRTUAL_ENV", "CONDA_")):
            env.pop(k, None)
    sysroot = env.get("SystemRoot") or r"C:\Windows"
    sys32 = os.path.join(sysroot, "System32")
    raw_path = env.get("PATH") or env.get("Path") or ""
    clean_parts = [sys32, sysroot]
    seen = {p.lower() for p in clean_parts}
    bad_markers = ("pyside6", "shiboken6", ".venv", "site-packages", "\\python3", "\\dlls")
    for part in raw_path.split(os.pathsep):
        p = part.strip()
        if not p:
            continue
        pl = p.lower().replace("/", "\\")
        if any(m in pl for m in bad_markers):
            continue
        if pl not in seen:
            seen.add(pl)
            clean_parts.append(p)
    env["PATH"] = os.pathsep.join(clean_parts)
    env.pop("Path", None)
    return env


def _shell_execute_open(target: str) -> bool:
    """直接通过 Win32 ShellExecuteW 通知已在运行的桌面 Shell 打开目录/文件，避免拉起受 PATH 污染的新 explorer.exe。"""
    if os.name != "nt":
        return False
    try:
        import ctypes

        rc = ctypes.windll.shell32.ShellExecuteW(None, "open", target, None, None, 1)
        return int(rc) > 32
    except Exception:
        return False


def select_path_in_os(path: Any) -> None:
    """在文件管理器中打开所在目录并高亮选中目标文件（优先纯净环境 explorer，彻底避免 PySide6 PATH 触发 0xc0000142）。"""
    s = str(path).strip()
    if not s:
        return
    norm = os.path.normpath(os.path.abspath(s))
    if os.name != "nt":
        open_path_in_os(norm)
        return
    sysroot = os.environ.get("SystemRoot") or r"C:\Windows"
    exp = os.path.join(sysroot, "explorer.exe")
    try:
        subprocess.Popen(
            [exp, f"/select,{norm}"],
            cwd=sysroot,
            env=_clean_windows_shell_env(),
            close_fds=True,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
        return
    except Exception:
        pass
    open_path_in_os(os.path.dirname(norm))


def open_path_in_os(path: Any) -> None:
    s = str(path).strip()
    if not s:
        return
    if s.startswith("http://") or s.startswith("https://"):
        if os.name == "nt":
            sysroot = os.environ.get("SystemRoot") or r"C:\Windows"
            cmd_exe = os.path.join(sysroot, "System32", "cmd.exe")
            try:
                subprocess.Popen(
                    [cmd_exe, "/c", "start", "", s],
                    cwd=sysroot,
                    env=_clean_windows_shell_env(),
                    close_fds=True,
                    **_SUBPROC_KWARGS,
                )
                return
            except Exception:
                pass
        import webbrowser

        if not webbrowser.open(s):
            _shell_execute_open(s)
        return

    norm = os.path.normpath(os.path.abspath(s))
    if os.name == "nt":
        sysroot = os.environ.get("SystemRoot") or r"C:\Windows"
        exp = os.path.join(sysroot, "explorer.exe")
        cmd_exe = os.path.join(sysroot, "System32", "cmd.exe")
        if os.path.isdir(norm):
            subprocess.Popen(
                [exp, norm],
                cwd=sysroot,
                env=_clean_windows_shell_env(),
                close_fds=True,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
            )
            return
        try:
            subprocess.Popen(
                [cmd_exe, "/c", "start", "", norm],
                cwd=sysroot,
                env=_clean_windows_shell_env(),
                close_fds=True,
                **_SUBPROC_KWARGS,
            )
            return
        except Exception:
            if not _shell_execute_open(norm):
                os.startfile(norm)
    else:
        os.startfile(norm)


def copy_gradio_file(src: Any, dest_dir: Path, prefix: str, default_ext: str) -> Optional[Path]:
    if not src:
        return None
    if isinstance(src, dict):
        src = src.get("video") or src.get("path") or src.get("url")
    if isinstance(src, (list, tuple)) and src:
        src = src[0]
    if not isinstance(src, str) or not src:
        return None

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    dst: Optional[Path] = None
    if os.path.isfile(src):
        ext = Path(src).suffix or default_ext
        dst = dest_dir / f"{prefix}_{ts}{ext}"
        try:
            shutil.copy2(src, dst)
        except PermissionError:
            # 目标目录不可写（例如以受限令牌运行）时，退回到项目内的可写目录
            fallback = APP_DIR / "outputs"
            fallback.mkdir(parents=True, exist_ok=True)
            dst = fallback / f"{prefix}_{ts}{ext}"
            shutil.copy2(src, dst)
        return dst
    if src.startswith("http://") or src.startswith("https://"):
        import requests

        ext = Path(src.split("?")[0]).suffix or default_ext
        dst = dest_dir / f"{prefix}_{ts}{ext}"
        r = requests.get(src, timeout=120)
        r.raise_for_status()
        try:
            dst.write_bytes(r.content)
        except PermissionError:
            fallback = APP_DIR / "outputs"
            fallback.mkdir(parents=True, exist_ok=True)
            dst = fallback / f"{prefix}_{ts}{ext}"
            dst.write_bytes(r.content)
        return dst
    return None


# ==============================================================================
# 后台线程 Worker（保证界面绝不卡死）
# ==============================================================================
class SubprocessStreamWorker(QThread):
    log_line = Signal(str)
    open_url = Signal(str)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(self, args: List[str], script_path: Optional[Path] = None, bridge: Optional[str] = None):
        super().__init__()
        self.args = args
        if bridge in ("colab", "kaggle"):
            self.bridge = bridge
        elif script_path is not None and Path(script_path).name == "kaggle_bridge.py":
            self.bridge = "kaggle"
        else:
            self.bridge = "colab"

    def run(self):
        try:
            proc = subprocess.Popen(
                build_bridge_cmd(self.bridge, self.args, unbuffered=True),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                **_SUBPROC_KWARGS,
            )
            found_url = ""
            err_msg = ""
            all_lines = []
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

    def __init__(self, fn: Callable[[], Any]):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            res = self.fn()
            self.succeeded.emit(res)
        except Exception as e:
            traceback.print_exc()
            self.failed.emit(str(e))


class ProgressStreamWorker(QThread):
    """订阅云端 /ec/events SSE 实时进度流（代理不支持流式时自动回退 /ec/progress 1.2s 轮询）。"""

    progress_update = Signal(dict)

    def __init__(self, base_url: str):
        super().__init__()
        self.base_url = base_url.rstrip("/")
        self._stop_flag = False

    def stop(self):
        self._stop_flag = True

    def run(self):
        import requests

        events_url = f"{self.base_url}/ec/events"
        poll_url = f"{self.base_url}/ec/progress"
        while not self._stop_flag:
            sse_ok = False
            try:
                with requests.get(events_url, stream=True, timeout=(5, 20)) as resp:
                    if resp.status_code == 200 and "text/event-stream" in (resp.headers.get("content-type") or ""):
                        sse_ok = True
                        for raw in resp.iter_lines(decode_unicode=True):
                            if self._stop_flag:
                                return
                            if not raw or not raw.startswith("data:"):
                                continue
                            payload = raw[5:].strip()
                            try:
                                snap = json.loads(payload)
                                if isinstance(snap, dict):
                                    self.progress_update.emit(snap)
                            except Exception:
                                pass
            except Exception:
                pass
            if self._stop_flag:
                return
            if not sse_ok:
                try:
                    r = requests.get(poll_url, timeout=4)
                    if r.status_code == 200:
                        snap = r.json()
                        if isinstance(snap, dict):
                            self.progress_update.emit(snap)
                    elif r.status_code in (404, 405):
                        return
                except Exception:
                    pass
                for _ in range(12):
                    if self._stop_flag:
                        return
                    time.sleep(0.1)
            else:
                time.sleep(0.5)


# ==============================================================================
# 主窗口
# ==============================================================================
DARK_QSS = """
QMainWindow, QWidget {
    background-color: #0f172a;
    color: #e2e8f0;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 13px;
}
QGroupBox {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 10px;
    margin-top: 10px;
    padding: 12px 10px 10px 10px;
    font-weight: bold;
    color: #f8fafc;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}
QLineEdit, QTextEdit, QComboBox, QSpinBox, QDoubleSpinBox, QListWidget {
    background-color: #0b1120;
    border: 1px solid #334155;
    border-radius: 7px;
    padding: 6px 8px;
    color: #f1f5f9;
}
QLineEdit:focus, QTextEdit:focus, QComboBox:focus {
    border: 1px solid #6366f1;
}
QPushButton {
    background-color: #334155;
    border: 1px solid #475569;
    border-radius: 7px;
    padding: 7px 12px;
    color: #f8fafc;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #475569;
}
QPushButton:disabled {
    background-color: #1e293b;
    color: #64748b;
}
QPushButton#PrimaryBtn {
    background-color: #4f46e5;
    border: 1px solid #6366f1;
    color: #ffffff;
}
QPushButton#PrimaryBtn:hover {
    background-color: #4338ca;
}
QPushButton#DangerBtn {
    background-color: #991b1b;
    border: 1px solid #dc2626;
    color: #ffffff;
}
QPushButton#DangerBtn:hover {
    background-color: #7f1d1d;
}
QTabWidget::pane {
    border: 1px solid #334155;
    border-radius: 10px;
    background-color: #1e293b;
    padding: 8px;
}
QTabBar::tab {
    background-color: #0f172a;
    border: 1px solid #334155;
    border-bottom: none;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    padding: 8px 16px;
    margin-right: 4px;
    color: #94a3b8;
    font-weight: 600;
}
QTabBar::tab:selected {
    background-color: #1e293b;
    color: #ffffff;
    border-color: #6366f1;
}
"""


class EasyColabT4Desktop(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("EasyKaggle-T4 Studio · Colab / Kaggle / 魔搭 / AMD Radeon Cloud 桌面工作台")
        self.resize(1380, 860)
        self.setStyleSheet(DARK_QSS)

        self.gradio_url: str = ""
        self.active_node: str = "colab"
        self.node_urls: dict = {"colab": "", "kaggle": "", "modelscope": "", "amd_radeon": "", "custom": ""}
        self.kaggle_nb_url: str = ""
        self.client: Any = None
        self.active_workers: List[QThread] = []
        self._ms_listen_token: int = 0
        self.relay_ch: str = ""
        self.relay_beacon_url: str = ""
        self._last_clip_url: str = ""

        self.last_img_path: Optional[Path] = None
        self.last_vid_path: Optional[Path] = None
        self.last_aud_path: Optional[Path] = None
        self.last_mux_path: Optional[Path] = None

        self.last_activity_ts: float = time.time()
        self.idle_triggered: bool = False
        self.idle_timer = QTimer(self)
        self.idle_timer.setInterval(1000)
        self.idle_timer.timeout.connect(self._on_idle_tick)

        self._build_ui()
        self._load_settings()
        self._apply_node_capabilities(self.active_node)
        self._init_clipboard_watcher()
        self._auto_probe_startup_url()
        if self.active_node in ("modelscope", "amd_radeon") and (self.relay_ch or self.relay_beacon_url):
            self._start_modelscope_beacon_listener(self.relay_beacon_url, self.relay_ch, target_node=self.active_node)
        self.idle_timer.start()
        self.refresh_auth_status()
        self.refresh_kaggle_status()
        self.refresh_history_list()

    # ------------------------------------------------------------------
    # UI 构建
    # ------------------------------------------------------------------
    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QHBoxLayout(root)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(10)

        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)

        # ==================== 左侧栏：连接与算力控制 ====================
        left_panel = QWidget()
        left_panel.setMinimumWidth(290)
        left_panel.setMaximumWidth(340)
        left_lay = QVBoxLayout(left_panel)
        left_lay.setContentsMargins(0, 0, 0, 0)

        title_lbl = QLabel("⚡ EasyKaggle-T4 Studio")
        title_lbl.setFont(QFont("Microsoft YaHei UI", 14, QFont.Bold))
        sub_lbl = QLabel("Colab · Kaggle · 魔搭 · AMD Radeon Cloud")
        sub_lbl.setStyleSheet("color: #94a3b8; font-size: 12px;")
        left_lay.addWidget(title_lbl)
        left_lay.addWidget(sub_lbl)

        # 1. 算力节点切换与部署
        auth_box = QGroupBox("1. 算力节点切换与部署")
        auth_lay = QVBoxLayout(auth_box)

        node_row = QHBoxLayout()
        node_row.addWidget(QLabel("算力节点:"))
        self.node_combo = QComboBox()
        self.node_combo.addItem("Google Colab (免费 T4 · 15GB)", "colab")
        self.node_combo.addItem("Kaggle Notebook (双卡 T4×2 · 30GB)", "kaggle")
        self.node_combo.addItem("魔搭 ModelScope (AMD 192G / NV 24G)", "modelscope")
        self.node_combo.addItem("AMD Radeon Cloud (1 GPU · 16核 55GB · ROCm 7.2)", "amd_radeon")
        self.node_combo.addItem("自定义算力节点 (其他云 / 本地)", "custom")
        node_row.addWidget(self.node_combo, stretch=1)
        auth_lay.addLayout(node_row)

        self.node_stack = QStackedWidget()

        # Page 0: Colab
        colab_page = QWidget()
        colab_lay = QVBoxLayout(colab_page)
        colab_lay.setContentsMargins(0, 4, 0, 0)
        self.auth_status_lbl = QLabel("正在检测本地授权...")
        self.auth_status_lbl.setWordWrap(True)
        colab_lay.addWidget(self.auth_status_lbl)

        auth_btn_row = QHBoxLayout()
        self.btn_refresh_auth = QPushButton("刷新")
        self.btn_bind_auth = QPushButton("绑定 / 换号")
        auth_btn_row.addWidget(self.btn_refresh_auth)
        auth_btn_row.addWidget(self.btn_bind_auth)
        colab_lay.addLayout(auth_btn_row)

        self.btn_wake_t4 = QPushButton("🚀 一键唤醒免费 T4 并部署")
        self.btn_wake_t4.setObjectName("PrimaryBtn")
        self.btn_wake_t4.setMinimumHeight(38)
        colab_lay.addWidget(self.btn_wake_t4)

        colab_web_row = QHBoxLayout()
        self.btn_open_colab_web = QPushButton("📒 Colab 网页")
        self.btn_locate_ipynb = QPushButton("📄 定位 Notebook")
        colab_web_row.addWidget(self.btn_open_colab_web)
        colab_web_row.addWidget(self.btn_locate_ipynb)
        colab_lay.addLayout(colab_web_row)
        self.node_stack.addWidget(colab_page)

        # Page 1: Kaggle T4x2
        kaggle_page = QWidget()
        kaggle_lay = QVBoxLayout(kaggle_page)
        kaggle_lay.setContentsMargins(0, 4, 0, 0)
        kaggle_info = QLabel("⚡ 双卡 T4×2 (30GB 显存 · 30GB 内存 · 30h/周)")
        kaggle_info.setStyleSheet("color: #38bdf8; font-size: 12px;")
        kaggle_info.setWordWrap(True)
        kaggle_lay.addWidget(kaggle_info)

        self.kaggle_nb_input = QLineEdit("")
        self.kaggle_nb_input.setPlaceholderText("可选：Kaggle Notebook 编辑页 URL（留空打开控制台）")
        kaggle_lay.addWidget(self.kaggle_nb_input)

        self.btn_wake_kaggle = QPushButton("🚀 一键同步并唤醒 Kaggle T4×2")
        self.btn_wake_kaggle.setObjectName("PrimaryBtn")
        self.btn_wake_kaggle.setMinimumHeight(36)
        kaggle_lay.addWidget(self.btn_wake_kaggle)

        kaggle_web_row = QHBoxLayout()
        self.btn_open_kaggle_web = QPushButton("🌐 Kaggle 控制台")
        self.btn_cleanup_kaggle = QPushButton("🧹 清理排队任务")
        kaggle_web_row.addWidget(self.btn_open_kaggle_web)
        kaggle_web_row.addWidget(self.btn_cleanup_kaggle)
        kaggle_lay.addLayout(kaggle_web_row)

        self.btn_copy_kaggle_cell = QPushButton("📋 复制一键启动 Cell（不覆盖 ComfyUI）")
        kaggle_lay.addWidget(self.btn_copy_kaggle_cell)

        kaggle_sub_row = QHBoxLayout()
        self.btn_locate_kaggle_ipynb = QPushButton("📄 Kaggle 专版")
        self.btn_bind_kaggle_json = QPushButton("🔑 绑定 API Token")
        kaggle_sub_row.addWidget(self.btn_locate_kaggle_ipynb)
        kaggle_sub_row.addWidget(self.btn_bind_kaggle_json)
        kaggle_lay.addLayout(kaggle_sub_row)

        self.kaggle_auth_lbl = QLabel("ℹ️ 网页端可直接启动；绑定 kaggle.json 可选")
        self.kaggle_auth_lbl.setStyleSheet("color: #94a3b8; font-size: 12px;")
        self.kaggle_auth_lbl.setWordWrap(True)
        kaggle_lay.addWidget(self.kaggle_auth_lbl)
        self.node_stack.addWidget(kaggle_page)

        # Page 2: 魔搭 ModelScope (AMD 192G / NV 24G)
        ms_page = QWidget()
        ms_lay = QVBoxLayout(ms_page)
        ms_lay.setContentsMargins(0, 4, 0, 0)
        ms_info = QLabel(
            "🔥 AMD 192G 显存 · 200G 内存 · 100h免费\n"
            "自动满血 BF16（跳过 4-bit）+ 国内镜像 + 隧道自动回传"
        )
        ms_info.setStyleSheet("color: #38bdf8; font-size: 12px;")
        ms_info.setWordWrap(True)
        ms_lay.addWidget(ms_info)

        self.btn_ms_copy_and_listen = QPushButton("🚀 复制一键启动 Cell（自动监听直连）")
        self.btn_ms_copy_and_listen.setObjectName("PrimaryBtn")
        self.btn_ms_copy_and_listen.setMinimumHeight(36)
        ms_lay.addWidget(self.btn_ms_copy_and_listen)

        ms_web_row = QHBoxLayout()
        self.btn_open_ms_web = QPushButton("🌐 魔搭 Notebook")
        self.btn_locate_ms_ipynb = QPushButton("📄 魔搭专版")
        ms_web_row.addWidget(self.btn_open_ms_web)
        ms_web_row.addWidget(self.btn_locate_ms_ipynb)
        ms_lay.addLayout(ms_web_row)

        self.btn_ms_copy_sh = QPushButton("💻 复制 Terminal 终端启动命令")
        ms_lay.addWidget(self.btn_ms_copy_sh)

        self.ms_status_lbl = QLabel("💡 在魔搭点 AMD 192G「启动」→ 粘贴运行即可自动回传链接")
        self.ms_status_lbl.setStyleSheet("color: #94a3b8; font-size: 12px;")
        self.ms_status_lbl.setWordWrap(True)
        ms_lay.addWidget(self.ms_status_lbl)
        self.node_stack.addWidget(ms_page)

        # Page 3: AMD Radeon Cloud (1 GPU · 16核 55GB · ROCm 7.2)
        amd_page = QWidget()
        amd_lay = QVBoxLayout(amd_page)
        amd_lay.setContentsMargins(0, 4, 0, 0)
        amd_info = QLabel(
            "🔴 AMD Radeon Cloud · W7900D 48G · 55G 内存 · ROCm 7.2\n"
            "自动调用官方 rc-tunnel 穿透 + 满血 BF16 常驻 + 国内镜像"
        )
        amd_info.setStyleSheet("color: #38bdf8; font-size: 12px;")
        amd_info.setWordWrap(True)
        amd_lay.addWidget(amd_info)

        self.btn_amd_copy_and_listen = QPushButton("🚀 复制一键启动 Cell（自动监听直连）")
        self.btn_amd_copy_and_listen.setObjectName("PrimaryBtn")
        self.btn_amd_copy_and_listen.setMinimumHeight(36)
        amd_lay.addWidget(self.btn_amd_copy_and_listen)

        amd_web_row = QHBoxLayout()
        self.btn_open_amd_web = QPushButton("🌐 Radeon Cloud")
        self.btn_locate_amd_ipynb = QPushButton("📄 ROCm 专版")
        amd_web_row.addWidget(self.btn_open_amd_web)
        amd_web_row.addWidget(self.btn_locate_amd_ipynb)
        amd_lay.addLayout(amd_web_row)

        self.btn_amd_copy_sh = QPushButton("💻 复制 Terminal 终端启动命令")
        amd_lay.addWidget(self.btn_amd_copy_sh)

        self.amd_status_lbl = QLabel("💡 在 Radeon Cloud 启动 Notebook → 粘贴运行即可自动回传链接")
        self.amd_status_lbl.setStyleSheet("color: #94a3b8; font-size: 12px;")
        self.amd_status_lbl.setWordWrap(True)
        amd_lay.addWidget(self.amd_status_lbl)
        self.node_stack.addWidget(amd_page)

        # Page 4: 自定义节点
        custom_page = QWidget()
        custom_lay = QVBoxLayout(custom_page)
        custom_lay.setContentsMargins(0, 4, 0, 0)
        custom_info = QLabel(
            "🖥️ 可用于 AutoDL / 仙宫云 / 本地独显等任意算力平台：\n"
            "在远端运行 easycolab_t4_app.py 后，把生成的公网或内网链接粘贴到下方连接即可。"
        )
        custom_info.setStyleSheet("color: #cbd5e1; font-size: 12px;")
        custom_info.setWordWrap(True)
        custom_lay.addWidget(custom_info)
        self.btn_locate_server_py = QPushButton("📄 定位 easycolab_t4_app.py")
        custom_lay.addWidget(self.btn_locate_server_py)
        custom_lay.addStretch(1)
        self.node_stack.addWidget(custom_page)

        auth_lay.addWidget(self.node_stack)
        left_lay.addWidget(auth_box)

        # 2. 当前节点服务连接
        conn_box = QGroupBox("2. 当前节点服务连接")
        conn_lay = QVBoxLayout(conn_box)
        self.url_input = QLineEdit()
        self.url_input.setPlaceholderText("粘贴 gradio.live / trycloudflare.com 链接")
        conn_lay.addWidget(self.url_input)

        conn_btn_row = QHBoxLayout()
        self.btn_connect = QPushButton("连接服务")
        self.btn_connect.setObjectName("PrimaryBtn")
        self.btn_open_webui = QPushButton("浏览器打开")
        conn_btn_row.addWidget(self.btn_connect)
        conn_btn_row.addWidget(self.btn_open_webui)
        conn_lay.addLayout(conn_btn_row)

        self.conn_state_lbl = QLabel("⚪ 未连接云端服务端")
        self.conn_state_lbl.setStyleSheet("color: #f59e0b;")
        self.conn_state_lbl.setWordWrap(True)
        conn_lay.addWidget(self.conn_state_lbl)
        left_lay.addWidget(conn_box)

        # 3. 显存与实例管理
        ctrl_box = QGroupBox("3. 闲置休眠与实例控制")
        ctrl_lay = QVBoxLayout(ctrl_box)

        idle_row = QHBoxLayout()
        idle_row.addWidget(QLabel("闲置自动释放:"))
        self.idle_combo = QComboBox()
        self.idle_combo.addItem("15 分钟", 15)
        self.idle_combo.addItem("30 分钟", 30)
        self.idle_combo.addItem("60 分钟", 60)
        self.idle_combo.addItem("关闭", 0)
        self.idle_combo.setCurrentIndex(1)  # 默认 30 分钟
        idle_row.addWidget(self.idle_combo, stretch=1)
        ctrl_lay.addLayout(idle_row)

        self.idle_status_lbl = QLabel("⏳ 闲置倒计时：未连接实例")
        self.idle_status_lbl.setStyleSheet("color: #94a3b8; font-size: 12px;")
        ctrl_lay.addWidget(self.idle_status_lbl)

        self.btn_unload_vram = QPushButton("🧹 一键释放云端 T4 显存")
        self.btn_open_out_dir = QPushButton("📂 打开本地成片目录")
        self.btn_stop_colab = QPushButton("🛑 停止并释放云端实例")
        self.btn_stop_colab.setObjectName("DangerBtn")
        ctrl_lay.addWidget(self.btn_unload_vram)
        ctrl_lay.addWidget(self.btn_open_out_dir)
        ctrl_lay.addWidget(self.btn_stop_colab)
        left_lay.addWidget(ctrl_box)

        left_lay.addStretch(1)
        splitter.addWidget(left_panel)

        # ==================== 中间区：4 大创作工作台 ====================
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_image_tab(), "🎨 AI 生图")
        self.tabs.addTab(self._build_video_tab(), "🎬 AI 视频")
        self.tabs.addTab(self._build_audio_tab(), "🎙️ 语音 & 克隆")
        self.tabs.addTab(self._build_mux_tab(), "🎞️ 一键配音合成")
        splitter.addWidget(self.tabs)

        # ==================== 右侧栏：运行日志 + 本地成片库 ====================
        right_panel = QWidget()
        right_panel.setMinimumWidth(280)
        right_panel.setMaximumWidth(360)
        right_lay = QVBoxLayout(right_panel)
        right_lay.setContentsMargins(0, 0, 0, 0)

        log_box = QGroupBox("运行日志")
        log_lay = QVBoxLayout(log_box)
        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        log_lay.addWidget(self.log_view)
        btn_clear_log = QPushButton("清空日志")
        btn_clear_log.clicked.connect(self.log_view.clear)
        log_lay.addWidget(btn_clear_log)
        btn_fetch_log = QPushButton("📥 拉取云端日志")
        btn_fetch_log.clicked.connect(self.fetch_remote_log)
        log_lay.addWidget(btn_fetch_log)
        right_lay.addWidget(log_box, stretch=3)

        hist_box = QGroupBox("本机历史成片（双击打开）")
        hist_lay = QVBoxLayout(hist_box)
        self.hist_list = QListWidget()
        self.hist_list.itemDoubleClicked.connect(self._on_hist_double_click)
        hist_lay.addWidget(self.hist_list)
        btn_ref_hist = QPushButton("🔄 刷新成片列表")
        btn_ref_hist.clicked.connect(self.refresh_history_list)
        hist_lay.addWidget(btn_ref_hist)
        right_lay.addWidget(hist_box, stretch=2)

        splitter.addWidget(right_panel)
        splitter.setSizes([300, 760, 310])

        # 事件绑定
        self.node_combo.currentIndexChanged.connect(self._on_node_changed)
        self.kaggle_nb_input.editingFinished.connect(self._save_settings)
        self.btn_refresh_auth.clicked.connect(self.refresh_auth_status)
        self.btn_bind_auth.clicked.connect(self.start_oauth_bind)
        self.btn_wake_t4.clicked.connect(self.start_wake_t4)
        self.btn_wake_kaggle.clicked.connect(self.start_wake_kaggle)
        self.btn_open_kaggle_web.clicked.connect(self.open_kaggle_web)
        self.btn_cleanup_kaggle.clicked.connect(self.cleanup_kaggle_queued)
        self.btn_copy_kaggle_cell.clicked.connect(self.copy_kaggle_launcher_cell)
        self.btn_locate_kaggle_ipynb.clicked.connect(
            lambda: select_path_in_os(KAGGLE_NOTEBOOK_IPYNB)
        )
        self.btn_bind_kaggle_json.clicked.connect(self.bind_kaggle_json)
        self.btn_ms_copy_and_listen.clicked.connect(self.copy_modelscope_launcher_cell_and_listen)
        self.btn_open_ms_web.clicked.connect(lambda: open_path_in_os(DEFAULT_MODELSCOPE_URL))
        self.btn_locate_ms_ipynb.clicked.connect(
            lambda: select_path_in_os(MODELSCOPE_NOTEBOOK_IPYNB)
        )
        self.btn_ms_copy_sh.clicked.connect(self.copy_modelscope_terminal_cmd)
        self.btn_amd_copy_and_listen.clicked.connect(self.copy_amd_radeon_launcher_cell_and_listen)
        self.btn_open_amd_web.clicked.connect(lambda: open_path_in_os(DEFAULT_AMD_RADEON_URL))
        self.btn_locate_amd_ipynb.clicked.connect(
            lambda: select_path_in_os(MODELSCOPE_NOTEBOOK_IPYNB)
        )
        self.btn_amd_copy_sh.clicked.connect(self.copy_amd_radeon_terminal_cmd)
        self.btn_locate_server_py.clicked.connect(
            lambda: select_path_in_os(SERVER_PY)
        )
        self.btn_connect.clicked.connect(self.connect_gradio)
        self.btn_open_webui.clicked.connect(self.open_webui_browser)
        self.btn_open_colab_web.clicked.connect(lambda: open_path_in_os("https://colab.research.google.com/"))
        self.btn_locate_ipynb.clicked.connect(
            lambda: select_path_in_os(NOTEBOOK_IPYNB)
        )
        self.btn_unload_vram.clicked.connect(self.unload_remote_vram)
        self.btn_open_out_dir.clicked.connect(self.open_local_out_dir)
        self.btn_stop_colab.clicked.connect(lambda: self.stop_all_colab(auto_triggered=False))
        self.idle_combo.currentIndexChanged.connect(self._on_idle_setting_changed)

    def _build_image_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)

        form = QFormLayout()
        self.img_node_hint_lbl = QLabel("")
        self.img_node_hint_lbl.setStyleSheet("color: #38bdf8; font-size: 12px; padding-bottom: 2px;")
        self.img_node_hint_lbl.setWordWrap(True)
        lay.addWidget(self.img_node_hint_lbl)

        self.img_model = QComboBox()
        form.addRow("生图模型:", self.img_model)

        self.img_ratio = QComboBox()
        self.img_ratio.addItems(
            [
                "3:4 竖版海报 (768 × 1024)",
                "1:1 方形 (1024 × 1024)",
                "16:9 横屏 (1024 × 576)",
                "9:16 竖屏壁纸/短视频 (576 × 1024)",
                "4:3 横版配图 (1024 × 768)",
                "快速预览 (768 × 768)",
            ]
        )
        form.addRow("画幅比例:", self.img_ratio)

        param_row = QHBoxLayout()
        self.img_steps = QSpinBox()
        self.img_steps.setRange(1, 50)
        self.img_steps.setValue(4)
        self.img_cfg = QDoubleSpinBox()
        self.img_cfg.setRange(0.0, 12.0)
        self.img_cfg.setSingleStep(0.5)
        self.img_cfg.setValue(1.0)
        self.img_rand = QCheckBox("随机种子")
        self.img_rand.setChecked(True)
        param_row.addWidget(QLabel("步数:"))
        param_row.addWidget(self.img_steps)
        param_row.addWidget(QLabel("CFG:"))
        param_row.addWidget(self.img_cfg)
        param_row.addWidget(self.img_rand)
        form.addRow("采样参数:", param_row)
        lay.addLayout(form)

        # 一键模板按钮
        preset_row = QHBoxLayout()
        p0 = QPushButton("模板: FLUX.2极速")
        pq = QPushButton("模板: Qwen2.1海报")
        p1 = QPushButton("模板: 汉服中文海报")
        p2 = QPushButton("模板: 写实电影人像")
        p3 = QPushButton("模板: 赛博二次元")
        p5 = QPushButton("模板: Kolors国潮")
        self.img_preset_buttons = {
            "flux2_klein": p0,
            "qwen_image_21": pq,
            "z_image_turbo": p1,
            "realvisxl": p2,
            "animagine4": p3,
            "kolors": p5,
        }
        p0.clicked.connect(
            lambda: self._fill_img_preset(
                "flux2_klein",
                "极简京都秋日旅行海报，清晨薄雾中的朱红鸟居与石板路，落叶飘散在暖金色晨光里，商业摄影级光影与细腻材质，85mm 浅景深",
                "",
            )
        )
        pq.clicked.connect(
            lambda: self._fill_img_preset(
                "qwen_image_21",
                "新中式植物志展陈海报，深绿釉色陶瓷花瓶插着几枝带露水的白色玉兰花，柔和自然侧光，顶部精致宋体大字「春山玉兰」，底部小字「2026 东方美学特展」，构图高级克制",
                "",
            )
        )
        p1.clicked.connect(
            lambda: self._fill_img_preset(
                "z_image_turbo",
                "电影级写实摄影，一位身穿红色刺绣汉服的中国年轻女子站在西安大雁塔夜景前，手持折扇，灯笼暖光映照面部，海报顶部有精致金色书法字「长安夜」，超高清细节",
                "",
            )
        )
        p2.clicked.connect(
            lambda: self._fill_img_preset(
                "realvisxl",
                "Cinematic editorial portrait photography of a young woman in a cozy rainy Tokyo cafe at night, warm tungsten bokeh lights, 85mm lens, f/1.4, natural skin texture",
                "low quality, blurry, deformed, cartoon, watermark",
            )
        )
        p3.clicked.connect(
            lambda: self._fill_img_preset(
                "animagine4",
                "masterpiece, best quality, 1girl, silver hair, cyberpunk jacket, standing on neon rooftop overlooking rainy city at night, glowing holograms",
                "lowres, bad anatomy, bad hands, worst quality, blurry",
            )
        )
        p5.clicked.connect(
            lambda: self._fill_img_preset(
                "kolors",
                "国潮电影级写实人像，江南水乡清晨薄雾中的古风少女撑油纸伞走过青石板桥，柔美晨光穿透柳枝，皮肤质感真实细腻，85mm大光圈浅景深",
                "模糊，低画质，畸形手指，水印",
            )
        )
        for pb in (p0, pq, p1, p2, p3, p5):
            preset_row.addWidget(pb)
        lay.addLayout(preset_row)

        self.img_prompt = QTextEdit()
        self.img_prompt.setPlaceholderText("输入画面提示词（FLUX.2 Klein / Qwen-Image 2.1 / Z-Image 直接写中文即可）...")
        self.img_prompt.setMaximumHeight(95)
        self.img_neg = QLineEdit("low quality, blurry, deformed, watermark")
        lay.addWidget(QLabel("画面提示词 (Prompt):"))
        lay.addWidget(self.img_prompt)
        lay.addWidget(QLabel("反向提示词 (Negative Prompt):"))
        lay.addWidget(self.img_neg)

        btn_row = QHBoxLayout()
        self.btn_gen_img = QPushButton("✨ 一键生成图片")
        self.btn_gen_img.setObjectName("PrimaryBtn")
        self.btn_gen_img.setMinimumHeight(38)
        self.btn_send_img_i2v = QPushButton("➡️ 发送至「图生视频 I2V」")
        btn_row.addWidget(self.btn_gen_img, stretch=2)
        btn_row.addWidget(self.btn_send_img_i2v, stretch=1)
        lay.addLayout(btn_row)

        prog_row = QHBoxLayout()
        self.img_progress_bar = QProgressBar()
        self.img_progress_bar.setRange(0, 100)
        self.img_progress_bar.setValue(0)
        self.img_progress_bar.setMaximumHeight(16)
        self.img_progress_bar.setVisible(False)
        self.img_progress_lbl = QLabel("")
        self.img_progress_lbl.setStyleSheet("color: #38bdf8; font-size: 12px;")
        self.img_progress_lbl.setVisible(False)
        prog_row.addWidget(self.img_progress_bar, stretch=1)
        prog_row.addWidget(self.img_progress_lbl, stretch=2)
        lay.addLayout(prog_row)

        self.img_preview = QLabel("生成后的图片将在此高清预览并自动保存到本机")
        self.img_preview.setAlignment(Qt.AlignCenter)
        self.img_preview.setMinimumHeight(280)
        self.img_preview.setStyleSheet("background-color: #0b1120; border: 1px dashed #334155; border-radius: 8px;")
        lay.addWidget(self.img_preview, stretch=1)

        self.img_model.currentIndexChanged.connect(self._on_img_model_changed)
        self.btn_gen_img.clicked.connect(self.run_generate_image)
        self.btn_send_img_i2v.clicked.connect(self.send_image_to_i2v)
        return w

    def _build_video_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)

        form = QFormLayout()
        self.vid_node_hint_lbl = QLabel("")
        self.vid_node_hint_lbl.setStyleSheet("color: #38bdf8; font-size: 12px; padding-bottom: 2px;")
        self.vid_node_hint_lbl.setWordWrap(True)
        lay.addWidget(self.vid_node_hint_lbl)

        self.vid_model = QComboBox()
        form.addRow("视频模型:", self.vid_model)

        self.vid_res = QComboBox()
        self.vid_res.addItems(
            [
                "640 × 384 (16:9 省显存快速 · T4 推荐)",
                "832 × 480 (16:9 480P 标准高清)",
                "384 × 640 (9:16 竖屏短视频 · T4 推荐)",
                "480 × 832 (9:16 480P 竖屏高清)",
                "512 × 512 (1:1 方形)",
            ]
        )
        form.addRow("分辨率:", self.vid_res)

        pr = QHBoxLayout()
        self.vid_frames = QSpinBox()
        self.vid_frames.setRange(17, 81)
        self.vid_frames.setValue(33)
        self.vid_fps = QSpinBox()
        self.vid_fps.setRange(12, 30)
        self.vid_fps.setValue(16)
        self.vid_steps = QSpinBox()
        self.vid_steps.setRange(15, 50)
        self.vid_steps.setValue(28)
        self.vid_cfg = QDoubleSpinBox()
        self.vid_cfg.setRange(1.0, 9.0)
        self.vid_cfg.setValue(5.0)
        pr.addWidget(QLabel("帧数:"))
        pr.addWidget(self.vid_frames)
        pr.addWidget(QLabel("FPS:"))
        pr.addWidget(self.vid_fps)
        pr.addWidget(QLabel("步数:"))
        pr.addWidget(self.vid_steps)
        pr.addWidget(QLabel("CFG:"))
        pr.addWidget(self.vid_cfg)
        form.addRow("视频参数:", pr)

        i2v_row = QHBoxLayout()
        self.vid_init_path = QLineEdit()
        self.vid_init_path.setPlaceholderText("图生视频 (I2V) 首帧图片路径，可留空")
        btn_pick_i2v = QPushButton("选择图片")
        btn_pick_i2v.clicked.connect(lambda: self._pick_file(self.vid_init_path, "Images (*.png *.jpg *.jpeg *.webp)"))
        i2v_row.addWidget(self.vid_init_path)
        i2v_row.addWidget(btn_pick_i2v)
        form.addRow("首帧参考图:", i2v_row)
        lay.addLayout(form)

        preset_row = QHBoxLayout()
        vp1 = QPushButton("模板: 橘猫海滩(Wan中文)")
        vp2 = QPushButton("模板: 赛博夜景航拍(LTX)")
        self.vid_preset_buttons = {"wan21": vp1, "ltx_t2v": vp2}
        vp1.clicked.connect(
            lambda: self._fill_vid_preset(
                "wan21",
                "一只可爱的橘猫戴着小太阳镜坐在海边沙滩椅上，海浪轻轻拍打沙滩，夕阳金光洒满海面，镜头缓慢推近，电影级质感，自然动态",
            )
        )
        vp2.clicked.connect(
            lambda: self._fill_vid_preset(
                "ltx_t2v",
                "A cinematic drone tracking shot gliding over a glowing cyberpunk neon street in the rain at night, reflections shimmering on wet asphalt, photorealistic",
            )
        )
        preset_row.addWidget(vp1)
        preset_row.addWidget(vp2)
        lay.addLayout(preset_row)

        self.vid_prompt = QTextEdit()
        self.vid_prompt.setPlaceholderText("输入视频画面与运镜描述（Wan2.1 支持中文，LTX 推荐英文）...")
        self.vid_prompt.setMaximumHeight(105)
        self.vid_neg = QLineEdit("worst quality, blurry, jittery, distorted, watermark")
        lay.addWidget(QLabel("视频提示词:"))
        lay.addWidget(self.vid_prompt)
        lay.addWidget(QLabel("反向提示词:"))
        lay.addWidget(self.vid_neg)

        self.btn_gen_vid = QPushButton("🎬 开始生成视频（约需 1~4 分钟）")
        self.btn_gen_vid.setObjectName("PrimaryBtn")
        self.btn_gen_vid.setMinimumHeight(40)
        lay.addWidget(self.btn_gen_vid)

        out_row = QHBoxLayout()
        self.vid_out_lbl = QLabel("尚未生成视频")
        self.vid_out_lbl.setWordWrap(True)
        self.btn_play_vid = QPushButton("▶ 播放视频")
        self.btn_send_vid_mux = QPushButton("➡️ 发送至「配音合成」")
        self.btn_play_vid.setEnabled(False)
        self.btn_send_vid_mux.setEnabled(False)
        out_row.addWidget(self.vid_out_lbl, stretch=2)
        out_row.addWidget(self.btn_play_vid)
        out_row.addWidget(self.btn_send_vid_mux)
        lay.addLayout(out_row)
        lay.addStretch(1)

        self.vid_model.currentIndexChanged.connect(self._on_vid_model_changed)
        self.btn_gen_vid.clicked.connect(self.run_generate_video)
        self.btn_play_vid.clicked.connect(lambda: self.last_vid_path and open_path_in_os(self.last_vid_path))
        self.btn_send_vid_mux.clicked.connect(self.send_video_to_mux)
        return w

    def _build_audio_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)

        self.aud_node_hint_lbl = QLabel("")
        self.aud_node_hint_lbl.setStyleSheet("color: #38bdf8; font-size: 12px; padding-bottom: 2px;")
        self.aud_node_hint_lbl.setWordWrap(True)
        lay.addWidget(self.aud_node_hint_lbl)

        self.aud_subtabs = QTabWidget()

        # Tab 0: Edge-TTS
        t_edge = QWidget()
        el = QFormLayout(t_edge)
        self.edge_voice = QComboBox()
        self.edge_voice.addItems(
            [
                "晓晓 · 温暖自然女声 (中文普通话)",
                "云希 · 阳光青年男声 (中文普通话)",
                "云扬 · 专业新闻男声 (中文普通话)",
                "晓伊 · 活泼可爱女声 (中文普通话)",
                "晓北 · 东北幽默女声 (中文方言)",
                "晓臻 · 温柔台湾女声 (台湾国语)",
                "晓曼 · 粤语女声 (香港粤语)",
                "Aria · 自然美式女声 (English)",
                "Guy · 磁性美式男声 (English)",
            ]
        )
        self.edge_text = QTextEdit("欢迎使用 EasyColab 免费 T4 桌面创作工作台，一键生成高清图片、创意视频和自然语音配音！")
        self.edge_text.setMaximumHeight(90)
        self.edge_rate = QSpinBox()
        self.edge_rate.setRange(-50, 50)
        self.edge_rate.setValue(0)
        self.btn_edge = QPushButton("⚡ 1 秒生成主播配音（0 显存占用）")
        self.btn_edge.setObjectName("PrimaryBtn")
        el.addRow("主播音色:", self.edge_voice)
        el.addRow("配音文案:", self.edge_text)
        el.addRow("语速调节(%):", self.edge_rate)
        el.addRow(self.btn_edge)
        self.aud_subtabs.addTab(t_edge, "⚡ Edge-TTS 主播")

        # Tab 1: F5-TTS
        t_f5 = QWidget()
        fl = QFormLayout(t_f5)
        ref_row = QHBoxLayout()
        self.f5_ref_path = QLineEdit()
        self.f5_ref_path.setPlaceholderText("选择 3~10 秒清晰人声音频 (.wav / .mp3)")
        btn_pick_ref = QPushButton("选择参考音")
        btn_pick_ref.clicked.connect(lambda: self._pick_file(self.f5_ref_path, "Audio (*.wav *.mp3 *.m4a *.flac)"))
        ref_row.addWidget(self.f5_ref_path)
        ref_row.addWidget(btn_pick_ref)
        self.f5_ref_text = QLineEdit()
        self.f5_ref_text.setPlaceholderText("参考音频里说的话（可留空自动识别）")
        self.f5_gen_text = QTextEdit()
        self.f5_gen_text.setPlaceholderText("输入想让克隆声音念出的新台词（支持中英文混排）...")
        self.f5_gen_text.setMaximumHeight(90)
        self.btn_f5 = QPushButton("🔥 F5-TTS 一键克隆并合成语音")
        self.btn_f5.setObjectName("PrimaryBtn")
        fl.addRow("参考音频:", ref_row)
        fl.addRow("参考文本:", self.f5_ref_text)
        fl.addRow("合成台词:", self.f5_gen_text)
        fl.addRow(self.btn_f5)
        self.aud_subtabs.addTab(t_f5, "🔥 F5-TTS 克隆")

        # Tab 2: GPT-SoVITS
        t_gsv = QWidget()
        gl = QFormLayout(t_gsv)
        gsv_ref_row = QHBoxLayout()
        self.gsv_ref_path = QLineEdit()
        self.gsv_ref_path.setPlaceholderText("选择 3~10 秒清晰参考音频 (.wav / .mp3)")
        btn_pick_gsv = QPushButton("选择参考音")
        btn_pick_gsv.clicked.connect(lambda: self._pick_file(self.gsv_ref_path, "Audio (*.wav *.mp3 *.m4a *.flac)"))
        gsv_ref_row.addWidget(self.gsv_ref_path)
        gsv_ref_row.addWidget(btn_pick_gsv)

        gsv_lang_row = QHBoxLayout()
        self.gsv_prompt_lang = QComboBox()
        self.gsv_prompt_lang.addItems(["zh", "en", "ja", "yue", "ko"])
        self.gsv_text_lang = QComboBox()
        self.gsv_text_lang.addItems(["zh", "en", "ja", "yue", "ko", "all_zh", "auto"])
        gsv_lang_row.addWidget(QLabel("参考语种:"))
        gsv_lang_row.addWidget(self.gsv_prompt_lang)
        gsv_lang_row.addWidget(QLabel("目标语种:"))
        gsv_lang_row.addWidget(self.gsv_text_lang)

        self.gsv_prompt_text = QLineEdit()
        self.gsv_prompt_text.setPlaceholderText("参考音频里说的话（建议填写以提高相似度）")
        self.gsv_gen_text = QTextEdit()
        self.gsv_gen_text.setPlaceholderText("输入想让 GPT-SoVITS 念出的新台词...")
        self.gsv_gen_text.setMaximumHeight(90)
        self.btn_gsv = QPushButton("🎭 GPT-SoVITS 一键克隆合成")
        self.btn_gsv.setObjectName("PrimaryBtn")
        gl.addRow("参考音频:", gsv_ref_row)
        gl.addRow("语种设置:", gsv_lang_row)
        gl.addRow("参考文本:", self.gsv_prompt_text)
        gl.addRow("合成台词:", self.gsv_gen_text)
        gl.addRow(self.btn_gsv)
        self.aud_subtabs.addTab(t_gsv, "🎭 GPT-SoVITS")

        # Tab 3: IndexTTS-2
        t_idx = QWidget()
        il = QFormLayout(t_idx)
        idx_ref_row = QHBoxLayout()
        self.idx_ref_path = QLineEdit()
        self.idx_ref_path.setPlaceholderText("选择 3~10 秒清晰参考音频 (.wav / .mp3)")
        btn_pick_idx = QPushButton("选择参考音")
        btn_pick_idx.clicked.connect(lambda: self._pick_file(self.idx_ref_path, "Audio (*.wav *.mp3 *.m4a *.flac)"))
        idx_ref_row.addWidget(self.idx_ref_path)
        idx_ref_row.addWidget(btn_pick_idx)
        self.idx_gen_text = QTextEdit()
        self.idx_gen_text.setPlaceholderText("输入中文、英文或长段旁白解说（IndexTTS-2 停顿/重音极其自然）...")
        self.idx_gen_text.setMaximumHeight(90)
        self.idx_emo_text = QLineEdit()
        self.idx_emo_text.setPlaceholderText("可选情感提示词：如 温柔叙事 / 激动兴奋 / 悲伤低沉")
        self.btn_indextts = QPushButton("🎯 IndexTTS-2 一键克隆合成（双卡自动放 GPU1）")
        self.btn_indextts.setObjectName("PrimaryBtn")
        il.addRow("参考音频:", idx_ref_row)
        il.addRow("合成台词:", self.idx_gen_text)
        il.addRow("情感风格:", self.idx_emo_text)
        il.addRow(self.btn_indextts)
        self.aud_subtabs.addTab(t_idx, "🎯 IndexTTS-2")

        # Tab 4: CosyVoice 2 (0.5B)
        t_cv = QWidget()
        cl = QFormLayout(t_cv)
        cv_ref_row = QHBoxLayout()
        self.cv_ref_path = QLineEdit()
        self.cv_ref_path.setPlaceholderText("选择 3~10 秒清晰参考音频 (.wav / .mp3)")
        btn_pick_cv = QPushButton("选择参考音")
        btn_pick_cv.clicked.connect(lambda: self._pick_file(self.cv_ref_path, "Audio (*.wav *.mp3 *.m4a *.flac)"))
        cv_ref_row.addWidget(self.cv_ref_path)
        cv_ref_row.addWidget(btn_pick_cv)
        self.cv_prompt_text = QLineEdit()
        self.cv_prompt_text.setPlaceholderText("参考音频原话文本（指令模式可留空）")
        self.cv_gen_text = QTextEdit()
        self.cv_gen_text.setPlaceholderText("输入要合成的台词...")
        self.cv_gen_text.setMaximumHeight(85)
        self.cv_instruct_text = QLineEdit()
        self.cv_instruct_text.setPlaceholderText("可选情感/方言指令：如 用四川话说 / 用开心激动的语气说")
        self.cv_speed = QDoubleSpinBox()
        self.cv_speed.setRange(0.6, 1.5)
        self.cv_speed.setSingleStep(0.05)
        self.cv_speed.setValue(1.0)
        self.btn_cosyvoice = QPushButton("🗣️ CosyVoice 2 一键合成（双卡自动放 GPU1）")
        self.btn_cosyvoice.setObjectName("PrimaryBtn")
        cl.addRow("参考音频:", cv_ref_row)
        cl.addRow("参考文本:", self.cv_prompt_text)
        cl.addRow("合成台词:", self.cv_gen_text)
        cl.addRow("情感/方言:", self.cv_instruct_text)
        cl.addRow("语速倍率:", self.cv_speed)
        cl.addRow(self.btn_cosyvoice)
        self.aud_subtabs.addTab(t_cv, "🗣️ CosyVoice 2")

        lay.addWidget(self.aud_subtabs)

        aud_out_row = QHBoxLayout()
        self.aud_out_lbl = QLabel("尚未生成音频")
        self.aud_out_lbl.setWordWrap(True)
        self.btn_play_aud = QPushButton("▶ 试听音频")
        self.btn_send_aud_mux = QPushButton("➡️ 发送至「配音合成」")
        self.btn_play_aud.setEnabled(False)
        self.btn_send_aud_mux.setEnabled(False)
        aud_out_row.addWidget(self.aud_out_lbl, stretch=2)
        aud_out_row.addWidget(self.btn_play_aud)
        aud_out_row.addWidget(self.btn_send_aud_mux)
        lay.addLayout(aud_out_row)

        self.btn_edge.clicked.connect(self.run_edge_tts)
        self.btn_f5.clicked.connect(self.run_f5_tts)
        self.btn_gsv.clicked.connect(self.run_gpt_sovits)
        self.btn_indextts.clicked.connect(self.run_indextts2)
        self.btn_cosyvoice.clicked.connect(self.run_cosyvoice2)
        self.btn_play_aud.clicked.connect(lambda: self.last_aud_path and open_path_in_os(self.last_aud_path))
        self.btn_send_aud_mux.clicked.connect(self.send_audio_to_mux)
        return w

    def _build_mux_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addWidget(QLabel("将无声 AI 视频 + 克隆/主播配音 + 可选背景音乐 (BGM) 一键合成为有声 MP4 成品。"))

        form = QFormLayout()
        r1 = QHBoxLayout()
        self.mux_vid_path = QLineEdit()
        b1 = QPushButton("选择视频")
        b1.clicked.connect(lambda: self._pick_file(self.mux_vid_path, "Video (*.mp4 *.mov *.webm)"))
        r1.addWidget(self.mux_vid_path)
        r1.addWidget(b1)
        form.addRow("输入视频:", r1)

        r2 = QHBoxLayout()
        self.mux_voice_path = QLineEdit()
        b2 = QPushButton("选择配音")
        b2.clicked.connect(lambda: self._pick_file(self.mux_voice_path, "Audio (*.wav *.mp3 *.m4a)"))
        r2.addWidget(self.mux_voice_path)
        r2.addWidget(b2)
        form.addRow("人声配音:", r2)

        r3 = QHBoxLayout()
        self.mux_bgm_path = QLineEdit()
        self.mux_bgm_path.setPlaceholderText("可选")
        b3 = QPushButton("选择 BGM")
        b3.clicked.connect(lambda: self._pick_file(self.mux_bgm_path, "Audio (*.wav *.mp3 *.m4a)"))
        r3.addWidget(self.mux_bgm_path)
        r3.addWidget(b3)
        form.addRow("背景音乐:", r3)

        vr = QHBoxLayout()
        self.mux_vvol = QDoubleSpinBox()
        self.mux_vvol.setRange(0.0, 2.0)
        self.mux_vvol.setSingleStep(0.1)
        self.mux_vvol.setValue(1.0)
        self.mux_bvol = QDoubleSpinBox()
        self.mux_bvol.setRange(0.0, 1.5)
        self.mux_bvol.setSingleStep(0.05)
        self.mux_bvol.setValue(0.25)
        self.mux_loop = QCheckBox("配音更长时自动循环视频")
        self.mux_loop.setChecked(True)
        vr.addWidget(QLabel("人声音量:"))
        vr.addWidget(self.mux_vvol)
        vr.addWidget(QLabel("BGM音量:"))
        vr.addWidget(self.mux_bvol)
        vr.addWidget(self.mux_loop)
        form.addRow("混音选项:", vr)
        lay.addLayout(form)

        self.btn_mux = QPushButton("🎬 一键合成有声视频 (MP4)")
        self.btn_mux.setObjectName("PrimaryBtn")
        self.btn_mux.setMinimumHeight(40)
        lay.addWidget(self.btn_mux)

        mr = QHBoxLayout()
        self.mux_out_lbl = QLabel("尚未合成有声成品")
        self.mux_out_lbl.setWordWrap(True)
        self.btn_play_mux = QPushButton("▶ 播放有声成品")
        self.btn_play_mux.setEnabled(False)
        mr.addWidget(self.mux_out_lbl, stretch=2)
        mr.addWidget(self.btn_play_mux)
        lay.addLayout(mr)
        lay.addStretch(1)

        self.btn_mux.clicked.connect(self.run_mux_av)
        self.btn_play_mux.clicked.connect(lambda: self.last_mux_path and open_path_in_os(self.last_mux_path))
        return w

    # ------------------------------------------------------------------
    # 辅助与设置
    # ------------------------------------------------------------------
    def log(self, msg: str):
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        self.log_view.append(line)
        # 落盘：窗口关闭/日志被滚动覆盖后，排查故障时日志不会凭空消失
        try:
            with open(LOCAL_LOG_FILE, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass

    def fetch_remote_log(self):
        """从云端拉取完整运行日志（含 traceback），排查生图失败用。"""
        if not self._require_client():
            return
        w = CallableWorker(lambda: self.client.predict(200, api_name="/get_recent_log"))
        w.succeeded.connect(lambda txt: self.log(f"📥 远端日志：\n{txt}"))
        w.failed.connect(lambda e: self.log(f"❌ 拉取远端日志失败：{e}"))
        self._launch_worker(w)

    def _pick_file(self, target_edit: QLineEdit, filt: str):
        path, _ = QFileDialog.getOpenFileName(self, "选择文件", str(LOCAL_OUT_ROOT), filt)
        if path:
            target_edit.setText(path)

    def _fill_img_preset(self, img_id: str, prompt: str, neg: str):
        spec = IMAGE_MODEL_SPECS.get(img_id)
        if spec:
            idx = self.img_model.findData(spec["api_key"])
            if idx >= 0:
                self.img_model.setCurrentIndex(idx)
        self.img_prompt.setPlainText(prompt)
        self.img_neg.setText(neg)

    def _fill_vid_preset(self, vid_id: str, prompt: str):
        spec = VIDEO_MODEL_SPECS.get(vid_id)
        if spec:
            idx = self.vid_model.findData(spec["api_key"])
            if idx >= 0:
                self.vid_model.setCurrentIndex(idx)
        self.vid_prompt.setPlainText(prompt)

    def _on_img_model_changed(self, idx: int):
        api_key = self.img_model.itemData(idx)
        if not api_key:
            return
        for spec in IMAGE_MODEL_SPECS.values():
            if spec["api_key"] == api_key:
                self.img_steps.setValue(spec["steps"])
                self.img_cfg.setValue(spec["cfg"])
                break

    def _on_vid_model_changed(self, idx: int):
        api_key = self.vid_model.itemData(idx)
        if not api_key:
            return
        for spec in VIDEO_MODEL_SPECS.values():
            if spec["api_key"] == api_key:
                self.vid_fps.setValue(spec["fps"])
                self.vid_steps.setValue(spec["steps"])
                self.vid_cfg.setValue(spec["cfg"])
                break

    def _apply_node_capabilities(self, node_key: str):
        """根据当前选择的算力节点动态刷新可用生图 / 视频 / 语音项目，隐藏无法拉起的项目。"""
        caps = NODE_CAPABILITIES.get(node_key, NODE_CAPABILITIES["custom"])

        # 1. 生图模型下拉与模板按钮
        prev_img_key = self.img_model.currentData()
        img_ids = caps["img_ids"]
        img_labels = caps.get("img_labels", {})
        self.img_model.blockSignals(True)
        self.img_model.clear()
        for mid in img_ids:
            spec = IMAGE_MODEL_SPECS[mid]
            disp = img_labels.get(mid, spec["default_label"])
            self.img_model.addItem(disp, spec["api_key"])
        restore_img_idx = self.img_model.findData(prev_img_key) if prev_img_key else -1
        self.img_model.setCurrentIndex(restore_img_idx if restore_img_idx >= 0 else 0)
        self.img_model.blockSignals(False)
        self._on_img_model_changed(self.img_model.currentIndex())
        for mid, btn in self.img_preset_buttons.items():
            btn.setVisible(mid in img_ids)
        self.img_node_hint_lbl.setText(caps["img_hint"])

        # 2. 视频模型下拉与模板按钮
        prev_vid_key = self.vid_model.currentData()
        vid_ids = caps["vid_ids"]
        vid_labels = caps.get("vid_labels", {})
        self.vid_model.blockSignals(True)
        self.vid_model.clear()
        for vid in vid_ids:
            spec = VIDEO_MODEL_SPECS[vid]
            disp = vid_labels.get(vid, spec["default_label"])
            self.vid_model.addItem(disp, spec["api_key"])
        restore_vid_idx = self.vid_model.findData(prev_vid_key) if prev_vid_key else -1
        self.vid_model.setCurrentIndex(restore_vid_idx if restore_vid_idx >= 0 else 0)
        self.vid_model.blockSignals(False)
        self._on_vid_model_changed(self.vid_model.currentIndex())
        for vid, btn in self.vid_preset_buttons.items():
            btn.setVisible(vid in vid_ids)
        self.btn_send_img_i2v.setVisible("ltx_i2v" in vid_ids)
        self.vid_node_hint_lbl.setText(caps["vid_hint"])

        # 3. 语音引擎子标签页（隐藏不兼容或无法拉起的引擎）
        aud_ids = set(caps["aud_ids"])
        first_visible_tab = 0
        found_visible = False
        for tidx, engine_id in enumerate(AUDIO_ENGINE_ORDER):
            visible = engine_id in aud_ids
            self.aud_subtabs.setTabVisible(tidx, visible)
            if visible and not found_visible:
                first_visible_tab = tidx
                found_visible = True
        cur_tab = self.aud_subtabs.currentIndex()
        if 0 <= cur_tab < len(AUDIO_ENGINE_ORDER) and AUDIO_ENGINE_ORDER[cur_tab] not in aud_ids:
            self.aud_subtabs.setCurrentIndex(first_visible_tab)
        is_dual = node_key == "kaggle"
        self.btn_indextts.setText("🎯 IndexTTS-2 一键克隆合成（双卡自动放 GPU1）" if is_dual else "🎯 IndexTTS-2 一键克隆合成")
        self.btn_cosyvoice.setText("🗣️ CosyVoice 2 一键合成（双卡自动放 GPU1）" if is_dual else "🗣️ CosyVoice 2 一键合成")
        self.aud_node_hint_lbl.setText(caps["aud_hint"])

    def _node_display_name(self, node_key: Optional[str] = None) -> str:
        k = node_key or self.active_node
        if k == "kaggle":
            return "Kaggle 双卡 T4×2"
        if k == "modelscope":
            return "魔搭 ModelScope (AMD 192G / NV 24G)"
        if k == "amd_radeon":
            return "AMD Radeon Cloud (1 GPU · 16核 55GB · ROCm 7.2)"
        if k == "custom":
            return "自定义算力节点"
        return "Colab 免费 T4"

    def _on_node_changed(self, idx: int):
        prev_node = self.active_node
        self.node_urls[prev_node] = self.url_input.text().strip()
        new_node = self.node_combo.currentData() or "colab"
        self.active_node = new_node
        self.node_stack.setCurrentIndex(idx)
        self._apply_node_capabilities(new_node)
        self.url_input.setText(self.node_urls.get(new_node, ""))
        self.client = None
        self.gradio_url = ""
        if new_node in ("modelscope", "amd_radeon") and (self.relay_ch or self.relay_beacon_url):
            self._start_modelscope_beacon_listener(self.relay_beacon_url, self.relay_ch, target_node=new_node)
        self.conn_state_lbl.setText(f"⚪ 已切换至 {self._node_display_name(new_node)}（请连接服务端）")
        self.conn_state_lbl.setStyleSheet("color: #f59e0b;")
        self._save_settings()
        self.log(f"🔀 已切换算力节点：{self._node_display_name(new_node)}")

    def open_local_out_dir(self):
        target_dir = LOCAL_OUT_ROOT if _is_dir_writable(LOCAL_OUT_ROOT) else FALLBACK_OUT_ROOT
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            open_path_in_os(target_dir)
            self.log(f"📂 已打开本地成片目录：{target_dir}")
        except Exception as e:
            QMessageBox.warning(self, "打开目录失败", f"目录：{target_dir}\n错误：{e}")

    def open_kaggle_web(self):
        url = (self.kaggle_nb_input.text().strip() or DEFAULT_KAGGLE_NB_URL).strip()
        self.kaggle_nb_url = url
        self._save_settings()
        open_path_in_os(url)

    def _build_kaggle_launcher_cell(self) -> str:
        app_bytes = SERVER_PY.read_text(encoding="utf-8").encode("utf-8")
        b64_payload = base64.b64encode(zlib.compress(app_bytes, 9)).decode("ascii")
        lines = [
            "# EasyColab-T4 Studio · Kaggle T4x2 一键启动 Cell（不修改原有 ComfyUI 环境）",
            "import base64, os, subprocess, sys, zlib",
            f"_PAYLOAD = {b64_payload!r}",
            "_APP_PATH = '/kaggle/working/easycolab_t4_app.py'",
            "os.makedirs('/kaggle/working', exist_ok=True)",
            "with open(_APP_PATH, 'wb') as _f:",
            "    _f.write(zlib.decompress(base64.b64decode(_PAYLOAD)))",
            "print('✅ 已写入服务端脚本:', _APP_PATH)",
            "subprocess.run('which ffmpeg >/dev/null 2>&1 || (apt-get -qq update && apt-get -qq -y install ffmpeg >/dev/null 2>&1)', shell=True, check=False)",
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
            "    print('📦 首次运行，正在安装 EasyColab 引擎依赖（约 1~2 分钟）...')",
            "    subprocess.run([",
            "        sys.executable, '-m', 'pip', 'install', '-q', '-U',",
            "        'git+https://github.com/huggingface/diffusers.git',",
            "        'transformers', 'accelerate', 'bitsandbytes', 'sdnq',",
            "        'huggingface_hub', 'hf_transfer', 'ftfy', 'sentencepiece',",
            "        'imageio', 'imageio-ffmpeg', 'av', 'psutil', 'gradio', 'edge-tts',",
            "    ], check=True)",
            "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'f5-tts'], check=False)",
            "print('🚀 正在启动 EasyColab-T4 Studio（请等待下方出现 gradio.live 链接）...')",
            "subprocess.run([sys.executable, '-u', _APP_PATH], cwd='/kaggle/working', check=True)",
        ]
        return "\n".join(lines) + "\n"

    def copy_kaggle_launcher_cell(self):
        try:
            code = self._build_kaggle_launcher_cell()
            QApplication.clipboard().setText(code)
            self.log("📋 已复制 Kaggle 一键启动 Cell 代码到剪贴板（不覆盖 ComfyUI）。")
            QMessageBox.information(
                self,
                "已复制启动代码",
                "已把 Kaggle T4×2 一键启动代码复制到剪贴板！\n\n"
                "3 步即可启动（不影响现有 ComfyUI）：\n"
                "1. 点击上方「🌐 打开 Kaggle 控制台」（确认右侧 Accelerator 为 GPU T4 x2 且 Internet 开启）。\n"
                "2. 在笔记本末尾新建一个 Code Cell，直接粘贴（Ctrl+V）并点击运行。\n"
                "3. 等输出出现 https://xxxx.gradio.live 后，复制到左侧「当前节点服务连接」点击「连接服务」即可！",
            )
        except Exception as e:
            QMessageBox.warning(self, "生成启动代码失败", str(e))

    # ------------------------------------------------------------------
    # 魔搭 ModelScope (AMD 192G ROCm / NV 24G) 启动与自动回传连接
    # ------------------------------------------------------------------
    def _create_relay_beacon(self, reset_url: bool = False) -> Tuple[str, str]:
        import uuid
        import requests

        if not self.relay_ch:
            self.relay_ch = "ecms_" + uuid.uuid4().hex
        if not self.relay_beacon_url:
            try:
                r = requests.post(
                    "https://api.restful-api.dev/objects",
                    json={"name": "easykaggle_modelscope", "data": {"status": "waiting", "url": "", "logs": []}},
                    timeout=2.5,
                )
                if r.status_code in (200, 201):
                    oid = (r.json() or {}).get("id")
                    if oid:
                        self.relay_beacon_url = f"https://api.restful-api.dev/objects/{oid}"
            except Exception:
                pass
        elif reset_url:
            try:
                requests.put(
                    self.relay_beacon_url,
                    json={"name": "easykaggle_modelscope", "data": {"status": "waiting", "url": "", "logs": []}},
                    timeout=1.5,
                )
            except Exception:
                pass
        self._save_settings()
        return self.relay_beacon_url, self.relay_ch

    def _auto_probe_startup_url(self):
        """启动时静默探活剪贴板或上次保存的公网地址，若云端仍在线则免点击自动直连。"""
        cands = []
        try:
            clip_txt = (QApplication.clipboard().text() or "").strip()
            if clip_txt and len(clip_txt) <= 300:
                m = re.search(r"https://[a-zA-Z0-9.-]+\.(?:radeon\.firstdg\.ai|trycloudflare\.com|gradio\.live)", clip_txt)
                if m:
                    cands.append(m.group(0).rstrip("/"))
        except Exception:
            pass
        saved_u = self.url_input.text().strip().rstrip("/")
        if saved_u.startswith("http") and saved_u not in cands:
            cands.append(saved_u)
        if not cands:
            return

        def _probe():
            import requests

            for u in cands:
                try:
                    r = requests.get(u, timeout=4.0, allow_redirects=True)
                    if r.status_code < 400:
                        return u
                except Exception:
                    continue
            return ""

        def _on_live(u: str):
            if not u or self.client is not None:
                return
            self._last_clip_url = u
            if u.endswith(".radeon.firstdg.ai") and self.active_node != "amd_radeon":
                idx = self.node_combo.findData("amd_radeon")
                if idx >= 0:
                    self.node_combo.setCurrentIndex(idx)
            self.url_input.setText(u)
            self.node_urls[self.active_node] = u
            self._save_settings()
            self.log(f"⚡ 启动自检发现云端服务在线，正在自动直连：{u}")
            self.connect_gradio()

        w = CallableWorker(_probe)
        w.succeeded.connect(_on_live)
        w.failed.connect(lambda _e: None)
        self._launch_worker(w)

    def _init_clipboard_watcher(self):
        try:
            cb = QApplication.clipboard()
            if cb is not None:
                self._last_seen_clip_text = (cb.text() or "").strip()
                cb.dataChanged.connect(self._on_clipboard_changed)
            self._clip_timer = QTimer(self)
            self._clip_timer.setInterval(1500)
            self._clip_timer.timeout.connect(self._on_clipboard_changed)
            self._clip_timer.start()
        except Exception:
            pass

    def _on_clipboard_changed(self):
        try:
            txt = (QApplication.clipboard().text() or "").strip()
        except Exception:
            return
        if txt == getattr(self, "_last_seen_clip_text", ""):
            return
        self._last_seen_clip_text = txt
        if not txt or len(txt) > 300:
            return
        m = re.search(r"https://[a-zA-Z0-9.-]+\.(?:radeon\.firstdg\.ai|trycloudflare\.com|gradio\.live)", txt)
        if not m:
            return
        u = m.group(0).rstrip("/")
        if u == self._last_clip_url or (self.client is not None and u == self.gradio_url.rstrip("/")):
            return
        self._last_clip_url = u
        if u.endswith(".radeon.firstdg.ai") and self.active_node != "amd_radeon":
            idx = self.node_combo.findData("amd_radeon")
            if idx >= 0:
                self.node_combo.setCurrentIndex(idx)
        self.url_input.setText(u)
        self.node_urls[self.active_node] = u
        self._save_settings()
        self.log(f"📋 已从剪贴板自动捕获公网链接并开始直连：{u}")
        self.connect_gradio()

    def _build_modelscope_launcher_cell(self, beacon_url: str = "", ppng_ch: str = "") -> str:
        app_bytes = SERVER_PY.read_text(encoding="utf-8").encode("utf-8")
        b64_payload = base64.b64encode(zlib.compress(app_bytes, 9)).decode("ascii")
        ppng_url = f"https://ppng.io/{ppng_ch}" if ppng_ch else ""
        lines = [
            "# EasyKaggle-T4 Studio · AMD ROCm / 魔搭 / Radeon Cloud 一键启动 Cell",
            "import base64, json, os, re, shutil, socket, stat, subprocess, sys, threading, time, urllib.request, zlib",
            f"_PAYLOAD = {b64_payload!r}",
            f"_BEACON_URL = {beacon_url!r}",
            f"_PPNG_URL = {ppng_url!r}",
            "_WS = '/mnt/workspace' if os.path.isdir('/mnt/workspace') else os.getcwd()",
            "_BIN_DIR = '/tmp/ec_bin'",
            "os.makedirs(_BIN_DIR, exist_ok=True)",
            "_APP_PATH = os.path.join(_WS, 'easycolab_t4_app.py')",
            "_LOGS = []",
            "_FOUND_URL = ''",
            "",
            "# 清理上次中断遗留的占用端口或卡住的后台进程，避免 7860 端口或 pip 冲突",
            "for _pat in ('easycolab_t4_app.py', 'cloudflared', 'ec_venv/bin/python'):",
            "    subprocess.run(['pkill', '-9', '-f', _pat], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)",
            "time.sleep(0.8)",
            "",
            "def _pick_free_port(start=7860):",
            "    for _p in range(start, start + 30):",
            "        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as _s:",
            "            if _s.connect_ex(('127.0.0.1', _p)) != 0:",
            "                return _p",
            "    return start",
            "_PORT = _pick_free_port(7860)",
            "",
            "def _push_beacon(msg='', url=''):",
            "    global _FOUND_URL",
            "    if msg:",
            "        print(msg, flush=True)",
            "        _LOGS.append(msg)",
            "    if url:",
            "        _FOUND_URL = url",
            "    if _BEACON_URL:",
            "        body = json.dumps({'name': 'easykaggle_modelscope', 'data': {'status': 'ready' if _FOUND_URL else 'booting', 'url': _FOUND_URL, 'logs': _LOGS[-12:]}}).encode('utf-8')",
            "        for _ in range(2):",
            "            try:",
            "                req = urllib.request.Request(_BEACON_URL, data=body, headers={'Content-Type': 'application/json'}, method='PUT')",
            "                urllib.request.urlopen(req, timeout=8).read()",
            "                break",
            "            except Exception:",
            "                time.sleep(0.6)",
            "    if url and _PPNG_URL:",
            "        def _send():",
            "            try:",
            "                urllib.request.urlopen(urllib.request.Request(_PPNG_URL, data=('WAKE_URL:' + url).encode('utf-8'), method='POST'), timeout=20).read()",
            "            except Exception:",
            "                pass",
            "        threading.Thread(target=_send, daemon=True).start()",
            "",
            "def _dl_bin(urls, dst, min_bytes=1_000_000, max_bytes=120_000_000, max_seconds=25):",
            "    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)",
            "    _part = dst + '.part'",
            "    _ua = 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36'",
            "    for _u in urls:",
            "        try:",
            "            if os.path.exists(_part): os.remove(_part)",
            "            _req = urllib.request.Request(_u, headers={'User-Agent': _ua})",
            "            _t0 = time.time()",
            "            with urllib.request.urlopen(_req, timeout=8) as _resp, open(_part, 'wb') as _out:",
            "                _got = 0",
            "                while True:",
            "                    if time.time() - _t0 > max_seconds:",
            "                        raise TimeoutError(f'download exceeded {max_seconds}s')",
            "                    _chunk = _resp.read(65536)",
            "                    if not _chunk: break",
            "                    _got += len(_chunk)",
            "                    if _got > max_bytes: raise ValueError('binary too large')",
            "                    _out.write(_chunk)",
            "            if os.path.isfile(_part) and min_bytes <= os.path.getsize(_part) <= max_bytes:",
            "                os.replace(_part, dst)",
            "                os.chmod(dst, os.stat(dst).st_mode | stat.S_IEXEC)",
            "                return True",
            "        except Exception as _e:",
            "            if os.path.exists(_part): os.remove(_part)",
            "            if '403' in str(_e) or 'Forbidden' in str(_e):",
            "                continue",
            "            try:",
            "                _cr = subprocess.run(['curl', '-fsSL', '--connect-timeout', '4', '--max-time', '15', '-A', _ua, '-o', _part, _u], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)",
            "                if _cr.returncode == 0 and os.path.isfile(_part) and min_bytes <= os.path.getsize(_part) <= max_bytes:",
            "                    os.replace(_part, dst)",
            "                    os.chmod(dst, os.stat(dst).st_mode | stat.S_IEXEC)",
            "                    return True",
            "            except Exception:",
            "                pass",
            "            if os.path.exists(_part): os.remove(_part)",
            "    return False",
            "",
            "os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')",
            "os.makedirs(_WS, exist_ok=True)",
            "with open(_APP_PATH, 'wb') as _f:",
            "    _f.write(zlib.decompress(base64.b64decode(_PAYLOAD)))",
            "",
            "import torch",
            "_is_rocm = bool(getattr(torch.version, 'hip', None))",
            "_vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0",
            "_gname = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'",
            "_push_beacon(f'WAKE_LOG: ✅ 远端算力已就绪！GPU={_gname} ({_vram_gb:.1f}GB) | ROCm={_is_rocm} | 持久目录={_WS}')",
            "",
            "# 保护镜像预装的 ROCm/CUDA PyTorch，并将增量依赖持久化到持久盘 ec_venv（支持外层 /opt/venv 嵌套桥接）",
            "import glob as _glob, importlib.metadata as _imeta, site as _site",
            "_VENV_DIR = os.path.join(_WS, 'ec_venv')",
            "_VENV_PY = os.path.join(_VENV_DIR, 'bin', 'python')",
            "_PY_RUN = sys.executable",
            "_host_sites = []",
            "for _sd in list(_site.getsitepackages()) + [os.path.dirname(os.path.dirname(os.path.abspath(torch.__file__)))]:",
            "    if _sd and os.path.isdir(_sd) and _sd not in _host_sites:",
            "        _host_sites.append(_sd)",
            "def _sync_ec_venv_pth():",
            "    _cr = subprocess.run([_VENV_PY, '-c', 'import json, site; print(json.dumps(site.getsitepackages()))'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=True)",
            "    _c_dirs = [d for d in json.loads(_cr.stdout.strip() or '[]') if os.path.abspath(d).startswith(os.path.abspath(_VENV_DIR)) and os.path.isdir(d)]",
            "    if _c_dirs:",
            "        with open(os.path.join(_c_dirs[0], 'ec_host_site.pth'), 'w', encoding='utf-8') as _pf:",
            "            _pf.write('\\n'.join(_host_sites) + '\\n')",
            "try:",
            "    if os.path.isfile(_VENV_PY):",
            "        _sync_ec_venv_pth()",
            "        _vchk = subprocess.run(",
            "            [_VENV_PY, '-c', 'import os, sys, torch; p=os.path.abspath(torch.__file__); ok=(not p.startswith(sys.argv[1])) and ((not sys.argv[2]) or bool(getattr(torch.version, \"hip\", None))); sys.exit(0 if ok else 1)', os.path.abspath(_VENV_DIR), '1' if _is_rocm else ''],",
            "            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,",
            "        )",
            "        if _vchk.returncode != 0:",
            "            shutil.rmtree(_VENV_DIR, ignore_errors=True)",
            "    if not os.path.isfile(_VENV_PY):",
            "        subprocess.run([sys.executable, '-m', 'venv', '--system-site-packages', _VENV_DIR], check=True)",
            "        _sync_ec_venv_pth()",
            "    if os.path.isfile(_VENV_PY):",
            "        _vchk2 = subprocess.run([_VENV_PY, '-c', 'import torch'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)",
            "        if _vchk2.returncode == 0:",
            "            _PY_RUN = _VENV_PY",
            "except Exception:",
            "    _PY_RUN = sys.executable",
            "",
            "_mod_pkgs = [",
            "    ('diffusers', 'diffusers>=0.41.0'),",
            "    ('transformers', 'transformers'),",
            "    ('accelerate', 'accelerate'),",
            "    ('huggingface_hub', 'huggingface_hub'),",
            "    ('hf_transfer', 'hf_transfer'),",
            "    ('ftfy', 'ftfy'),",
            "    ('sentencepiece', 'sentencepiece'),",
            "    ('imageio', 'imageio'),",
            "    ('imageio_ffmpeg', 'imageio-ffmpeg'),",
            "    ('av', 'av'),",
            "    ('psutil', 'psutil'),",
            "    ('gradio', 'gradio'),",
            "    ('edge_tts', 'edge-tts'),",
            "]",
            "if (not _is_rocm) and _vram_gb < 46:",
            "    _mod_pkgs += [('bitsandbytes', 'bitsandbytes'), ('sdnq', 'sdnq')]",
            "_chk_code = (",
            "    'import json, re, importlib.util, importlib.metadata as im; '",
            "    'mods=' + json.dumps([m for m, _ in _mod_pkgs]) + '; '",
            "    'miss=[m for m in mods if importlib.util.find_spec(m) is None]; '",
            "    'dv=(im.version(\"diffusers\") if \"diffusers\" not in miss else \"0.0.0\"); '",
            "    'vt=tuple(int(x) for x in re.findall(\"[0-9]+\", dv)[:3]); '",
            "    'miss = miss + ([\"diffusers\"] if (\"diffusers\" not in miss and vt < (0, 41, 0)) else []); '",
            "    'print(json.dumps(miss))'",
            ")",
            "_missing_mods = []",
            "try:",
            "    _cr = subprocess.run([_PY_RUN, '-c', _chk_code], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=True)",
            "    _missing_mods = json.loads(_cr.stdout.strip() or '[]')",
            "except Exception:",
            "    _missing_mods = [m for m, _ in _mod_pkgs]",
            "_missing_pkgs = [pkg for mod, pkg in _mod_pkgs if mod in _missing_mods]",
            "if _missing_pkgs:",
            "    _push_beacon(f'WAKE_LOG: 📦 检测到 {len(_missing_pkgs)} 个缺失依赖，正在安装到持久目录 {_VENV_DIR}（保留原生 PyTorch，以后重开免装）...')",
            "    for _pt in _glob.glob('/tmp/pip-*'):",
            "        shutil.rmtree(_pt, ignore_errors=True)",
            "    _lock_lines = []",
            "    for _lk in ('torch', 'torchvision', 'torchaudio', 'triton'):",
            "        try:",
            "            _lv = _imeta.version(_lk)",
            "            if _lv and re.match(r'^[0-9]+(\\.[0-9a-zA-Z]+)*(\\+[0-9a-zA-Z._-]+)?$', _lv):",
            "                _lock_lines.append(f'{_lk}=={_lv}')",
            "        except Exception:",
            "            pass",
            "    _c_args = []",
            "    if _lock_lines:",
            "        _lock_file = '/tmp/ec_torch_lock.txt'",
            "        with open(_lock_file, 'w', encoding='utf-8') as _lf:",
            "            _lf.write('\\n'.join(_lock_lines) + '\\n')",
            "        _c_args = ['-c', _lock_file]",
            "    _pip_base = [_PY_RUN, '-m', 'pip', 'install', '-q', '--no-cache-dir', '--upgrade-strategy', 'only-if-needed'] + _c_args",
            "    _r = subprocess.run(_pip_base + ['-i', 'https://mirrors.aliyun.com/pypi/simple/', '--trusted-host', 'mirrors.aliyun.com'] + _missing_pkgs, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)",
            "    if _r.returncode != 0:",
            "        _r = subprocess.run(_pip_base + _missing_pkgs, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)",
            "        if _r.returncode != 0:",
            "            print(_r.stdout[-3000:], flush=True)",
            "            raise subprocess.CalledProcessError(_r.returncode, _r.args)",
            "    _push_beacon('WAKE_LOG: ✅ 依赖安装完成（已缓存到持久目录）！')",
            "else:",
            "    _push_beacon(f'WAKE_LOG: ⚡ 持久环境 {_VENV_DIR} 依赖已完整就绪，秒级跳过安装！')",
            "",
            "# 0) 优先检测 AMD Radeon Cloud 官方内置 rc-tunnel（无需外网 github/gradio.live）",
            "_RC_INSTALL = '/var/run/secrets/frp-self-service/install'",
            "_RC_BIN = os.path.expanduser('~/.local/bin/rc-tunnel')",
            "_use_rc = os.path.exists(_RC_INSTALL) or os.path.isfile(_RC_BIN)",
            "_url_re = re.compile(r'https://[a-zA-Z0-9.-]+\\.(?:radeon\\.firstdg\\.ai|trycloudflare\\.com|gradio\\.live)')",
            "_sent_url = ''",
            "def _emit_if_url(_txt, force=False):",
            "    global _sent_url",
            "    _m = _url_re.search(_txt)",
            "    if _m:",
            "        _u = _m.group(0)",
            "        if force or (_u != _sent_url):",
            "            _sent_url = _u",
            "            _push_beacon(f'WAKE_LOG: 🎉 公网链接已就绪：{_u}', url=_u)",
            "            print('\\n' + '=' * 72 + f'\\n🎉 公网直连地址（已同步回传，也可直接复制）：\\n👉 {_u}\\n' + '=' * 72 + '\\n', flush=True)",
            "",
            "if _use_rc:",
            "    if not os.path.isfile(_RC_BIN) and os.path.exists(_RC_INSTALL):",
            "        _push_beacon('WAKE_LOG: 🔧 正在安装 Radeon Cloud 官方 rc-tunnel 工具...')",
            "        subprocess.run([_RC_INSTALL], check=True)",
            "    subprocess.run([_RC_BIN, 'stop'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)",
            "    _env = os.environ.copy()",
            "    _env['EASYCOLAB_NO_SHARE'] = '1'",
            "    _env['EASYCOLAB_PORT'] = str(_PORT)",
            "    _push_beacon(f'WAKE_LOG: 🚀 正在启动 EasyKaggle 服务端与 Radeon 官方隧道 (端口 {_PORT})...')",
            "    _ap = subprocess.Popen([_PY_RUN, '-u', _APP_PATH], cwd=_WS, env=_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')",
            "    def _pump_rc():",
            "        for _l in _ap.stdout:",
            "            sys.stdout.write(_l); sys.stdout.flush()",
            "    threading.Thread(target=_pump_rc, daemon=True).start()",
            "    for _ in range(40):",
            "        if _ap.poll() is not None:",
            "            break",
            "        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as _s:",
            "            if _s.connect_ex(('127.0.0.1', _PORT)) == 0:",
            "                break",
            "        time.sleep(0.5)",
            "    _ex = subprocess.run([_RC_BIN, 'expose', '--port', str(_PORT)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)",
            "    print(_ex.stdout, flush=True)",
            "    _emit_if_url(_ex.stdout, force=True)",
            "    def _rc_watchdog():",
            "        _backoff = 3.0",
            "        while _ap.poll() is None:",
            "            time.sleep(20)",
            "            if _ap.poll() is not None: break",
            "            _st = subprocess.run([_RC_BIN, 'status'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)",
            "            if _st.returncode != 0 or ('running' not in _st.stdout.lower() and 'radeon.firstdg.ai' not in _st.stdout.lower()):",
            "                print(f'⚠️ 检测到 rc-tunnel 离线，{_backoff:.0f}s 后自动拉起自愈...', flush=True)",
            "                time.sleep(_backoff)",
            "                _re = subprocess.run([_RC_BIN, 'expose', '--port', str(_PORT)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)",
            "                print(_re.stdout, flush=True)",
            "                _emit_if_url(_re.stdout, force=True)",
            "                _backoff = min(30.0, _backoff * 2)",
            "            else:",
            "                _backoff = 3.0",
            "    threading.Thread(target=_rc_watchdog, daemon=True).start()",
            "    _ap.wait()",
            "    subprocess.run([_RC_BIN, 'stop'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)",
            "else:",
            "    # 1) 从 hf-mirror 预置 Gradio frpc_linux_amd64_v0.3（放 /tmp/ec_bin 赋 0755 并软链，兼容 noexec 挂载）",
            "    _frpc_name = 'frpc_linux_amd64_v0.3'",
            "    _frpc_targets = set([",
            "        os.path.join(_WS, '.cache', 'huggingface', 'gradio', 'frpc', _frpc_name),",
            "        os.path.join(os.path.expanduser('~'), '.cache', 'huggingface', 'gradio', 'frpc', _frpc_name),",
            "    ])",
            "    if os.environ.get('HF_HOME'):",
            "        _frpc_targets.add(os.path.join(os.environ['HF_HOME'], 'gradio', 'frpc', _frpc_name))",
            "    try:",
            "        import gradio.tunneling as _gt",
            "        _bf = getattr(_gt, 'BINARY_FOLDER', '')",
            "        _bn = getattr(_gt, 'BINARY_FILENAME', '') or _frpc_name",
            "        if _bf:",
            "            _frpc_targets.add(os.path.join(_bf, _bn))",
            "    except Exception:",
            "        pass",
            "    _frpc_exec = os.path.join(_BIN_DIR, _frpc_name)",
            "    _frpc_ws = os.path.join(_WS, _frpc_name)",
            "    if os.path.isfile(_frpc_ws) and os.path.getsize(_frpc_ws) > 5_000_000 and not os.path.isfile(_frpc_exec):",
            "        shutil.copy2(_frpc_ws, _frpc_exec)",
            "    if not (os.path.isfile(_frpc_exec) and os.path.getsize(_frpc_exec) > 5_000_000):",
            "        _push_beacon('WAKE_LOG: 🌐 正在通过 hf-mirror 预置 Gradio 穿透组件 (frpc)...')",
            "        _dl_bin([",
            "            'https://cdn-media.hf-mirror.com/frpc-gradio-0.3/frpc_linux_amd64',",
            "            'https://cdn-media.huggingface.co/frpc-gradio-0.3/frpc_linux_amd64',",
            "        ], _frpc_exec, min_bytes=5_000_000)",
            "    if os.path.isfile(_frpc_exec) and os.path.getsize(_frpc_exec) > 5_000_000:",
            "        os.chmod(_frpc_exec, 0o755)",
            "        for _ft in _frpc_targets:",
            "            try:",
            "                os.makedirs(os.path.dirname(_ft), exist_ok=True)",
            "                if os.path.lexists(_ft):",
            "                    os.remove(_ft)",
            "                os.symlink(_frpc_exec, _ft)",
            "            except Exception:",
            "                try:",
            "                    shutil.copy2(_frpc_exec, _ft)",
            "                    os.chmod(_ft, 0o755)",
            "                except Exception:",
            "                    pass",
            "        _push_beacon('WAKE_LOG: ✅ frpc 穿透组件已就绪 (hf-mirror)')",
            "",
            "    # 2) 获取并在 /tmp/ec_bin 验证可执行的 cloudflared（解决 /workspace 缺 +x 或 noexec 报错）",
            "    _cf_exec = os.path.join(_BIN_DIR, 'cloudflared')",
            "    _cf_ws = shutil.which('cloudflared') or os.path.join(_WS, 'cloudflared')",
            "    if _cf_ws and os.path.isfile(_cf_ws) and os.path.getsize(_cf_ws) > 5_000_000:",
            "        try:",
            "            shutil.copy2(_cf_ws, _cf_exec)",
            "        except Exception:",
            "            pass",
            "    if not (os.path.isfile(_cf_exec) and os.path.getsize(_cf_exec) > 5_000_000):",
            "        _push_beacon('WAKE_LOG: 🌐 正在检测 cloudflared 通道（6秒超时自动切 gradio.live）...')",
            "        _dl_bin([",
            "            'https://gh-proxy.com/https://github.com/cloudflare/cloudflared/releases/download/2026.11.0/cloudflared-linux-amd64',",
            "            'https://ghfast.top/https://github.com/cloudflare/cloudflared/releases/download/2026.11.0/cloudflared-linux-amd64',",
            "            'https://github.com/cloudflare/cloudflared/releases/download/2026.11.0/cloudflared-linux-amd64',",
            "        ], _cf_exec, min_bytes=10_000_000)",
            "    _use_cf = False",
            "    if os.path.isfile(_cf_exec) and os.path.getsize(_cf_exec) > 5_000_000:",
            "        try:",
            "            os.chmod(_cf_exec, 0o755)",
            "            _chk = subprocess.run([_cf_exec, '--version'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=5)",
            "            _use_cf = (_chk.returncode == 0)",
            "        except Exception as _ce:",
            "            print(f'⚠️ cloudflared 不可执行，自动切换 gradio.live: {_ce}', flush=True)",
            "    if not _use_cf:",
            "        _push_beacon('WAKE_LOG: ℹ️ 改用已预置的 gradio.live 通道...')",
            "",
            "    _cf_bin = _cf_exec",
            "    def _run_stack(use_cf_flag):",
            "        global _PORT",
            "        _PORT = _pick_free_port(7860)",
            "        _env = os.environ.copy()",
            "        _env['EASYCOLAB_NO_SHARE'] = '1' if use_cf_flag else '0'",
            "        _env['EASYCOLAB_PORT'] = str(_PORT)",
            "        _mode = 'cloudflared' if use_cf_flag else 'gradio.live (hf-mirror frpc)'",
            "        _push_beacon(f'WAKE_LOG: 🚀 正在启动 EasyKaggle 服务端与公网隧道 ({_mode} · 端口 {_PORT})...')",
            "        _ap = subprocess.Popen([_PY_RUN, '-u', _APP_PATH], cwd=_WS, env=_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')",
            "        def _pump():",
            "            for _l in _ap.stdout:",
            "                sys.stdout.write(_l); sys.stdout.flush()",
            "                _emit_if_url(_l)",
            "        threading.Thread(target=_pump, daemon=True).start()",
            "        for _ in range(30):",
            "            if _ap.poll() is not None:",
            "                break",
            "            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as _s:",
            "                if _s.connect_ex(('127.0.0.1', _PORT)) == 0:",
            "                    break",
            "            time.sleep(0.5)",
            "        _cp = None",
            "        if use_cf_flag:",
            "            _backoff = 2.0",
            "            _ever_got = False",
            "            while _ap.poll() is None:",
            "                _cp = subprocess.Popen([_cf_bin, 'tunnel', '--url', f'http://127.0.0.1:{_PORT}', '--no-autoupdate'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')",
            "                _cf_t0 = time.time()",
            "                _got_this = False",
            "                for _l in _cp.stdout:",
            "                    if 'trycloudflare.com' in _l or 'ERR' in _l:",
            "                        print(_l.strip(), flush=True)",
            "                    if _url_re.search(_l):",
            "                        _got_this = True; _ever_got = True; _backoff = 2.0",
            "                        _emit_if_url(_l, force=True)",
            "                    if (not _got_this) and (not _ever_got) and (time.time() - _cf_t0 > 25):",
            "                        print('⚠️ cloudflared 25秒未返回公网地址，自动切换 gradio.live 隧道...', flush=True)",
            "                        _cp.terminate(); _ap.terminate()",
            "                        return False",
            "                    if _ap.poll() is not None:",
            "                        return True",
            "                if not _ever_got:",
            "                    print('⚠️ cloudflared 隧道意外退出，自动切换 gradio.live 隧道...', flush=True)",
            "                    _ap.terminate()",
            "                    return False",
            "                if _ap.poll() is None:",
            "                    print(f'⚠️ cloudflared 隧道断开，{_backoff:.0f}s 后指数退避自愈重连...', flush=True)",
            "                    time.sleep(_backoff)",
            "                    _backoff = min(30.0, _backoff * 2)",
            "        _ap.wait()",
            "        if _cp and _cp.poll() is None:",
            "            _cp.terminate()",
            "        return True",
            "",
            "    if _use_cf:",
            "        if not _run_stack(True):",
            "            time.sleep(1)",
            "            _run_stack(False)",
            "    else:",
            "        _run_stack(False)",
        ]
        return "\n".join(lines) + "\n"

    def _start_modelscope_beacon_listener(self, beacon_url: str, ppng_ch: str, target_node: str = "modelscope"):
        self._ms_listen_token += 1
        my_tok = self._ms_listen_token
        is_amd = target_node == "amd_radeon"
        status_lbl = self.amd_status_lbl if is_amd else self.ms_status_lbl
        plat_name = "AMD Radeon Cloud" if is_amd else "魔搭"
        status_lbl.setText(f"📡 正在监听{plat_name}回传公网链接（运行后自动直连）...")
        status_lbl.setStyleSheet("color: #38bdf8; font-size: 12px;")

        def _poll():
            import threading as _th
            import requests

            ppng_res = {}
            if ppng_ch:
                def _listen_ppng():
                    try:
                        r = requests.get(f"https://ppng.io/{ppng_ch}", timeout=600)
                        if r.status_code == 200 and r.text.strip().startswith("WAKE_URL:"):
                            ppng_res["url"] = r.text.strip().split("WAKE_URL:", 1)[1].strip()
                    except Exception:
                        pass
                _th.Thread(target=_listen_ppng, daemon=True).start()

            def _is_url_live(cand: str) -> bool:
                try:
                    rr = requests.get(cand, timeout=4.5, allow_redirects=True)
                    return rr.status_code < 400
                except Exception:
                    return False

            deadline = time.time() + 600
            seen = set()
            dead_checked = {}
            while time.time() < deadline:
                if self._ms_listen_token != my_tok:
                    return {"cancelled": True}
                if ppng_res.get("url"):
                    return {"url": ppng_res["url"]}
                if beacon_url:
                    try:
                        rb = requests.get(beacon_url, timeout=8)
                        if rb.status_code == 200:
                            bdata = (rb.json() or {}).get("data") or {}
                            for lg in bdata.get("logs") or []:
                                if lg and lg not in seen:
                                    seen.add(lg)
                            u = (bdata.get("url") or "").strip()
                            if u.startswith("http"):
                                now_ts = time.time()
                                if now_ts - dead_checked.get(u, 0.0) >= 15.0:
                                    if _is_url_live(u):
                                        return {"url": u}
                                    dead_checked[u] = now_ts
                    except Exception:
                        pass
                time.sleep(2.5)
            return {"timeout": True}

        def _done(res: dict):
            if res.get("cancelled"):
                return
            u = (res.get("url") or "").strip()
            if u.startswith("http"):
                status_lbl.setText(f"🟢 已自动捕获{plat_name}公网链接：{u}")
                status_lbl.setStyleSheet("color: #22c55e; font-size: 12px;")
                self.node_urls[target_node] = u
                if self.active_node == target_node:
                    self.url_input.setText(u)
                    self._save_settings()
                    self.log(f"🎉 已自动收到 {plat_name} 链接并开始直连：{u}")
                    self.connect_gradio()
                else:
                    self._save_settings()
                    self.log(f"🎉 已自动收到 {plat_name} 链接（已保存至该节点）：{u}")
            else:
                status_lbl.setText("ℹ️ 监听超时，可直接把终端打印的公网链接贴到下方连接")
                status_lbl.setStyleSheet("color: #94a3b8; font-size: 12px;")

        w = CallableWorker(_poll)
        w.succeeded.connect(_done)
        w.failed.connect(lambda e: self.log(f"⚠️ {plat_name}回传监听异常：{e}"))
        self._launch_worker(w)

    def copy_modelscope_launcher_cell_and_listen(self):
        try:
            beacon_url, ppng_ch = self._create_relay_beacon(reset_url=True)
            code = self._build_modelscope_launcher_cell(beacon_url=beacon_url, ppng_ch=ppng_ch)
            QApplication.clipboard().setText(code)
            self.log("📋 已复制魔搭 AMD 192G / NV 24G 一键启动 Cell 到剪贴板，并已开启自动回传监听。")
            self._start_modelscope_beacon_listener(beacon_url, ppng_ch, target_node="modelscope")
            QMessageBox.information(
                self,
                "已复制魔搭一键启动代码（自动监听中）",
                "已把魔搭 ModelScope 一键启动代码复制到剪贴板，且本地桌面端已开始自动监听回传！\n\n"
                "3 步即可跑通 AMD 192G 满血 BF16：\n"
                "1. 点击上方「🌐 魔搭 Notebook」→ 启动你的 AMD GPU (192G) 或 NVIDIA (24G) 实例。\n"
                "2. 进入 JupyterLab 新建一个 Python Notebook，粘贴（Ctrl+V）并运行。\n"
                "3. 服务拉起后（约 1~2 分钟），本地桌面端会自动捕获 trycloudflare.com / gradio.live 链接并直连！",
            )
        except Exception as e:
            QMessageBox.warning(self, "生成魔搭启动代码失败", str(e))

    def copy_modelscope_terminal_cmd(self):
        try:
            beacon_url, ppng_ch = self._create_relay_beacon(reset_url=True)
            code = self._build_modelscope_launcher_cell(beacon_url=beacon_url, ppng_ch=ppng_ch)
            b64_cmd = base64.b64encode(code.encode("utf-8")).decode("ascii")
            sh_cmd = f"python3 -c \"import base64; exec(base64.b64decode('{b64_cmd}').decode('utf-8'))\""
            QApplication.clipboard().setText(sh_cmd)
            self.log("💻 已复制魔搭 Terminal 一行启动命令到剪贴板，并已开启自动回传监听。")
            self._start_modelscope_beacon_listener(beacon_url, ppng_ch, target_node="modelscope")
            QMessageBox.information(
                self,
                "已复制 Terminal 一行命令（自动监听中）",
                "已将魔搭 Terminal 一行启动命令复制到剪贴板！\n\n"
                "在魔搭实例里打开 Terminal（终端），直接粘贴回车即可运行；\n"
                "启动完成后本地桌面端会自动捕获公网链接并连接。",
            )
        except Exception as e:
            QMessageBox.warning(self, "生成终端命令失败", str(e))

    def copy_amd_radeon_launcher_cell_and_listen(self):
        try:
            beacon_url, ppng_ch = self._create_relay_beacon(reset_url=True)
            code = self._build_modelscope_launcher_cell(beacon_url=beacon_url, ppng_ch=ppng_ch)
            QApplication.clipboard().setText(code)
            self.log("📋 已复制 AMD Radeon Cloud (ROCm 7.2) 一键启动 Cell 到剪贴板，并已开启自动回传监听。")
            self._start_modelscope_beacon_listener(beacon_url, ppng_ch, target_node="amd_radeon")
            QMessageBox.information(
                self,
                "已复制 AMD Radeon Cloud 一键启动代码（自动监听中）",
                "已把 AMD Radeon Cloud (W7900D 48G · 55G RAM · ROCm 7.2) 一键启动代码复制到剪贴板，且本地桌面端已开始自动监听回传！\n\n"
                "3 步即可直连：\n"
                "1. 点击上方「🌐 Radeon Cloud」→ 启动 Notebook 实例并打开 JupyterLab。\n"
                "2. 新建或打开 Python Notebook，粘贴（Ctrl+V）并运行（已内置自动调用官方 `rc-tunnel` 暴露公网地址与 `/workspace/ec_venv` 持久环境）。\n"
                "3. 约 15~60 秒后控制台会输出 `https://rc-xxxx.radeon.firstdg.ai`（若机房代理拦截信标回传，只需在网页选中复制该地址，桌面端即自动捕获并直连，无需手动粘贴点击）！",
            )
        except Exception as e:
            QMessageBox.warning(self, "生成 AMD Radeon Cloud 启动代码失败", str(e))

    def copy_amd_radeon_terminal_cmd(self):
        try:
            beacon_url, ppng_ch = self._create_relay_beacon(reset_url=True)
            code = self._build_modelscope_launcher_cell(beacon_url=beacon_url, ppng_ch=ppng_ch)
            b64_cmd = base64.b64encode(code.encode("utf-8")).decode("ascii")
            sh_cmd = f"python3 -c \"import base64; exec(base64.b64decode('{b64_cmd}').decode('utf-8'))\""
            QApplication.clipboard().setText(sh_cmd)
            self.log("💻 已复制 AMD Radeon Cloud Terminal 一行启动命令到剪贴板，并已开启自动回传监听。")
            self._start_modelscope_beacon_listener(beacon_url, ppng_ch, target_node="amd_radeon")
            QMessageBox.information(
                self,
                "已复制 Terminal 一行命令（自动监听中）",
                "已将 AMD Radeon Cloud Terminal 一行启动命令复制到剪贴板！\n\n"
                "在 Radeon Cloud JupyterLab 里打开 Terminal（终端），直接粘贴回车即可运行；\n"
                "启动完成后本地桌面端会自动捕获公网链接并连接。",
            )
        except Exception as e:
            QMessageBox.warning(self, "生成终端命令失败", str(e))

    def refresh_kaggle_status(self):
        if (not IS_FROZEN) and (not KAGGLE_BRIDGE_PY.is_file()):
            return

        def _check():
            res = subprocess.run(
                build_bridge_cmd("kaggle", ["status"]),
                capture_output=True,
                text=True,
                encoding="utf-8",
                **_SUBPROC_KWARGS,
            )
            return json.loads(res.stdout.strip().splitlines()[-1])

        w = CallableWorker(_check)
        w.succeeded.connect(self._on_kaggle_status_ok)
        w.failed.connect(lambda e: self.kaggle_auth_lbl.setText(f"ℹ️ 网页端可直接启动（token 检测异常: {e}）"))
        self._launch_worker(w)

    def _extract_kaggle_username(self) -> str:
        url = self.kaggle_nb_input.text().strip()
        m = re.search(r"kaggle\.com/code/([^/]+)/", url)
        return m.group(1).strip() if m else ""

    def start_wake_kaggle(self):
        self.btn_wake_kaggle.setEnabled(False)
        self.log("🚀 开始同步最新服务端到 Kaggle 并开启自动回传连接（绕开批处理长队列）...")
        args = ["wake_kaggle", "--app-py", str(SERVER_PY), "--mode", "interactive"]
        uname = self._extract_kaggle_username()
        if uname:
            args += ["--username", uname]
        w = SubprocessStreamWorker(args, bridge="kaggle")
        w.log_line.connect(self.log)
        w.open_url.connect(open_path_in_os)
        w.finished_ok.connect(self._on_wake_kaggle_ok)
        w.failed.connect(self._on_wake_kaggle_fail)
        self._launch_worker(w)

    def cleanup_kaggle_queued(self):
        self.btn_cleanup_kaggle.setEnabled(False)
        self.log("🧹 正在清理 Kaggle 云端排队中的 EasyColab 临时任务...")
        uname = self._extract_kaggle_username()

        def _clean():
            cmd = build_bridge_cmd("kaggle", ["cleanup_queued"] + (["--username", uname] if uname else []))
            res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", **_SUBPROC_KWARGS)
            return json.loads(res.stdout.strip().splitlines()[-1])

        def _done(d: dict):
            self.btn_cleanup_kaggle.setEnabled(True)
            if not d.get("ok"):
                self.log(f"❌ 清理失败：{d.get('error', '未知错误')}")
                return
            deleted = d.get("deleted") or []
            errors = d.get("errors") or []
            if deleted:
                self.log(f"✅ 已清理并移除 Kaggle 排队任务：{', '.join(deleted)}")
            else:
                self.log("ℹ️ 当前没有排队中的 EasyColab 临时任务；若仍排队请检查网页端是否开着交互式笔记本。")
            for er in errors:
                self.log(f"⚠️ 移除 {er.get('ref')} 失败：{er.get('error')}")

        def _fail(e: str):
            self.btn_cleanup_kaggle.setEnabled(True)
            self.log(f"❌ 清理排队任务异常：{e}")

        w = CallableWorker(_clean)
        w.succeeded.connect(_done)
        w.failed.connect(_fail)
        self._launch_worker(w)

    def _on_wake_kaggle_ok(self, url: str):
        self.btn_wake_kaggle.setEnabled(True)
        if url.startswith("http"):
            self.url_input.setText(url)
            self._save_settings()
            self.log(f"✅ Kaggle T4×2 唤醒成功！公网链接：{url}")
            self.connect_gradio()
        else:
            self.log("⚠️ 未获取到 gradio.live 链接，请查看上方日志。")

    def _on_wake_kaggle_fail(self, err: str):
        self.btn_wake_kaggle.setEnabled(True)
        self.log(f"❌ Kaggle 自动唤醒失败：{err}")
        if "Token" in err or "kaggle.json" in err:
            ans = QMessageBox.question(
                self,
                "需要绑定 Kaggle API Token",
                f"{err}\n\n是否现在打开 Kaggle 设置页获取 API Token？",
                QMessageBox.Yes | QMessageBox.No,
            )
            if ans == QMessageBox.Yes:
                open_path_in_os("https://www.kaggle.com/settings")
        else:
            QMessageBox.information(
                self,
                "Kaggle 唤醒提示",
                f"自动唤醒返回：\n{err}\n\n"
                "💡 您也可以点击「📋 复制一键启动 Cell」，在 Kaggle 网页端直接运行后粘贴 gradio.live 链接连接。",
            )

    def _on_kaggle_status_ok(self, data: dict):
        if data.get("configured"):
            uname = data.get("username") or "已配置"
            rem = data.get("gpu_remaining_hours")
            tot = data.get("gpu_total_hours")
            if rem is not None and tot:
                self.kaggle_auth_lbl.setText(f"🟢 {uname} ｜ 剩余 GPU {rem:.1f}h / {tot:.0f}h")
            else:
                self.kaggle_auth_lbl.setText(f"🟢 已绑定 Kaggle API ({uname})")
            self.kaggle_auth_lbl.setStyleSheet("color: #22c55e; font-size: 12px;")
        else:
            self.kaggle_auth_lbl.setText("ℹ️ 网页端可直接启动；绑定 API Token 可一键同步唤醒")
            self.kaggle_auth_lbl.setStyleSheet("color: #94a3b8; font-size: 12px;")

    def bind_kaggle_json(self):
        from PySide6.QtWidgets import QInputDialog

        tok, ok = QInputDialog.getText(
            self,
            "绑定 Kaggle API Token",
            "请粘贴新版 Kaggle API Token（以 KGAT_ 开头）；\n若要导入旧版 kaggle.json 文件，请直接留空点 OK：",
        )
        if not ok:
            return

        tok = tok.strip()
        if tok:
            uname = self._extract_kaggle_username()
            if not uname:
                uname_in, ok_u = QInputDialog.getText(
                    self,
                    "填写 Kaggle 用户名",
                    "请输入您的 Kaggle 用户名（即主页链接 kaggle.com/<用户名> 中的那一段）：",
                )
                if ok_u and uname_in.strip():
                    uname = uname_in.strip()

            def _save_tok():
                extra = ["--username", uname] if uname else []
                cmd = build_bridge_cmd("kaggle", ["save_api_token", "--token", tok] + extra)
                res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", **_SUBPROC_KWARGS)
                return json.loads(res.stdout.strip().splitlines()[-1])

            w = CallableWorker(_save_tok)
            w.succeeded.connect(
                lambda d: (
                    self.log(f"✅ Kaggle API Token 已保存：{d.get('username') or '已绑定'} -> {d.get('token_path')}")
                    if d.get("ok")
                    else QMessageBox.warning(self, "保存失败", d.get("error", "未知错误")),
                    self.refresh_kaggle_status(),
                )
            )
            w.failed.connect(lambda e: QMessageBox.warning(self, "绑定失败", e))
            self._launch_worker(w)
            return

        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择从 Kaggle Account 导出的 kaggle.json",
            str(Path.home()),
            "Kaggle Token (kaggle.json);;JSON (*.json)",
        )
        if not path:
            return

        def _save():
            res = subprocess.run(
                build_bridge_cmd("kaggle", ["save_token", "--json-file", path]),
                capture_output=True,
                text=True,
                encoding="utf-8",
                **_SUBPROC_KWARGS,
            )
            return json.loads(res.stdout.strip().splitlines()[-1])

        w = CallableWorker(_save)
        w.succeeded.connect(
            lambda d: (
                self.log(f"✅ Kaggle API 凭据已保存：{d.get('username')} -> {d.get('token_path')}")
                if d.get("ok")
                else QMessageBox.warning(self, "保存失败", d.get("error", "未知错误")),
                self.refresh_kaggle_status(),
            )
        )
        w.failed.connect(lambda e: QMessageBox.warning(self, "绑定失败", e))
        self._launch_worker(w)

    def _load_settings(self):
        candidates = [p for p in (SETTINGS_FILE, FALLBACK_SETTINGS_FILE) if p.exists()]
        if candidates:
            candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            try:
                data = json.loads(candidates[0].read_text(encoding="utf-8"))
                saved_urls = data.get("node_urls")
                if isinstance(saved_urls, dict):
                    for k in ("colab", "kaggle", "modelscope", "amd_radeon", "custom"):
                        v = (saved_urls.get(k) or "").strip()
                        if v:
                            self.node_urls[k] = v
                legacy_u = (data.get("gradio_url") or "").strip()
                if legacy_u and not self.node_urls["colab"]:
                    self.node_urls["colab"] = legacy_u

                k_nb = (data.get("kaggle_nb_url") or "").strip()
                if k_nb:
                    self.kaggle_nb_url = k_nb
                    self.kaggle_nb_input.setText(k_nb)

                active = (data.get("active_node") or "colab").strip()
                if active not in ("colab", "kaggle", "modelscope", "amd_radeon", "custom"):
                    active = "colab"
                self.active_node = active

                self.node_combo.blockSignals(True)
                nidx = self.node_combo.findData(active)
                if nidx >= 0:
                    self.node_combo.setCurrentIndex(nidx)
                    self.node_stack.setCurrentIndex(nidx)
                self.node_combo.blockSignals(False)

                cur_u = self.node_urls.get(active, "")
                if cur_u:
                    self.url_input.setText(cur_u)

                idle_min = data.get("idle_minutes")
                if idle_min is not None:
                    idx = self.idle_combo.findData(int(idle_min))
                    if idx >= 0:
                        self.idle_combo.setCurrentIndex(idx)

                self.relay_ch = (data.get("relay_ch") or "").strip()
                self.relay_beacon_url = (data.get("relay_beacon_url") or "").strip()
            except Exception:
                pass

    def _save_settings(self):
        try:
            self.node_urls[self.active_node] = self.url_input.text().strip()
            k_nb = self.kaggle_nb_input.text().strip() or DEFAULT_KAGGLE_NB_URL
            self.kaggle_nb_url = k_nb
            payload = json.dumps(
                {
                    "active_node": self.active_node,
                    "node_urls": self.node_urls,
                    "kaggle_nb_url": k_nb,
                    "gradio_url": self.node_urls.get(self.active_node, ""),
                    "idle_minutes": int(self.idle_combo.currentData() or 0),
                    "relay_ch": self.relay_ch,
                    "relay_beacon_url": self.relay_beacon_url,
                },
                ensure_ascii=False,
                indent=2,
            )
            wrote_primary = False
            try:
                SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
                SETTINGS_FILE.write_text(payload, encoding="utf-8")
                wrote_primary = True
            except Exception:
                pass
            if (not wrote_primary) or FALLBACK_SETTINGS_FILE.exists():
                try:
                    FALLBACK_SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
                    FALLBACK_SETTINGS_FILE.write_text(payload, encoding="utf-8")
                except Exception:
                    pass
        except Exception:
            pass

    def touch_activity(self):
        self.last_activity_ts = time.time()
        self.idle_triggered = False

    def _sync_remote_idle_timeout(self):
        if self.client is None:
            return
        mins = int(self.idle_combo.currentData() or 0)
        cli = self.client

        def _sync():
            return cli.predict(mins, api_name="/set_idle_timeout")

        w = CallableWorker(_sync)
        w.succeeded.connect(lambda msg: msg and self.log(str(msg)))
        w.failed.connect(lambda _e: None)
        self._launch_worker(w)

    def _on_idle_setting_changed(self):
        self.touch_activity()
        self._save_settings()
        mins = int(self.idle_combo.currentData() or 0)
        if mins == 0:
            self.log("ℹ️ 已关闭闲置自动释放。")
        else:
            self.log(f"⏱️ 已设置闲置 {mins} 分钟自动停止并释放云端实例。")
        self._sync_remote_idle_timeout()

    def _on_idle_tick(self):
        mins = int(self.idle_combo.currentData() or 0)
        if self.client is None:
            self.idle_status_lbl.setText("⏳ 闲置倒计时：未连接实例")
            return
        if mins <= 0:
            self.idle_status_lbl.setText("⏸️ 已关闭闲置自动释放")
            return
        # 若有任务正在运行，不扣减闲置时间
        if any(w.isRunning() for w in self.active_workers):
            self.last_activity_ts = time.time()
            self.idle_status_lbl.setText(f"🟢 任务运行中 · 重置为 {mins:02d}:00")
            return
        rem = max(0, int(mins * 60 - (time.time() - self.last_activity_ts)))
        mm, ss = divmod(rem, 60)
        self.idle_status_lbl.setText(f"⏱️ 闲置倒计时：{mm:02d}:{ss:02d} 后自动释放")
        if rem <= 0 and not self.idle_triggered:
            self.idle_triggered = True
            self.log(f"⏰ 已连续闲置 {mins} 分钟，正在自动停止并释放 Colab 实例...")
            self.stop_all_colab(auto_triggered=True)

    def refresh_history_list(self):
        self.hist_list.clear()
        files = []
        scan_dirs = [LOCAL_IMG_DIR, LOCAL_VID_DIR, LOCAL_AUD_DIR, LOCAL_MUX_DIR]
        if FALLBACK_OUT_ROOT not in scan_dirs:
            scan_dirs.append(FALLBACK_OUT_ROOT)
        for d in scan_dirs:
            if d.is_dir():
                try:
                    files.extend([p for p in d.iterdir() if p.is_file() and not p.name.startswith(".")])
                except Exception:
                    pass
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for p in files[:40]:
            item = QListWidgetItem(f"[{p.parent.name}] {p.name}")
            item.setData(Qt.UserRole, str(p))
            self.hist_list.addItem(item)

    def closeEvent(self, event):
        self._stop_img_progress_stream()
        for w in list(self.active_workers):
            if w.isRunning():
                w.quit()
                w.wait(1500)
        super().closeEvent(event)

    def _on_hist_double_click(self, item: QListWidgetItem):
        p = item.data(Qt.UserRole)
        if p and os.path.exists(p):
            open_path_in_os(Path(p))

    def _launch_worker(self, worker: QThread):
        self.active_workers.append(worker)
        worker.finished.connect(lambda: self.active_workers.remove(worker) if worker in self.active_workers else None)
        worker.start()

    # ------------------------------------------------------------------
    # Colab 认证与一键唤醒 T4
    # ------------------------------------------------------------------
    def refresh_auth_status(self):
        w = SubprocessStreamWorker(["auth_status"])
        w.finished_ok.connect(self._on_auth_status_ok)
        w.failed.connect(lambda e: self.auth_status_lbl.setText(f"⚠️ 检测失败: {e}"))
        self._launch_worker(w)

    def _on_auth_status_ok(self, out: str):
        try:
            data = json.loads(out.strip().splitlines()[-1])
            if data.get("logged_in"):
                email = data.get("email") or "已授权 Google 账号"
                bal = data.get("paid_balance", 0.0)
                act = data.get("active_assignments", 0)
                self.auth_status_lbl.setText(f"🟢 {email}\nCU 余额: {bal:.2f} ｜ 活跃实例: {act}")
            else:
                self.auth_status_lbl.setText("⚪ 尚未绑定 Google 账号，请点击「绑定 / 换号」")
        except Exception:
            self.auth_status_lbl.setText("⚠️ 无法解析账号状态")

    def start_oauth_bind(self):
        def _fetch_accounts():
            res = subprocess.run(
                build_bridge_cmd("colab", ["list_accounts"]),
                capture_output=True,
                text=True,
                encoding="utf-8",
                **_SUBPROC_KWARGS,
            )
            return json.loads(res.stdout.strip().splitlines()[-1])

        w = CallableWorker(_fetch_accounts)
        w.succeeded.connect(self._choose_or_bind_account)
        w.failed.connect(lambda _e: self._begin_new_oauth_flow())
        self._launch_worker(w)

    def _choose_or_bind_account(self, data: dict):
        accounts = data.get("accounts") or []
        current = (data.get("current") or "").strip()
        if accounts:
            from PySide6.QtWidgets import QInputDialog

            add_opt = "➕ 授权并绑定新的 Google 账号..."
            logout_opt = "🚪 退出当前 Google 账号（清除本地凭据）"
            choices = [
                f"{acc}  (当前)" if acc.lower() == current.lower() else acc
                for acc in accounts
            ] + [add_opt, logout_opt]
            picked, ok = QInputDialog.getItem(
                self,
                "Google 账号切换 / 绑定",
                "选择已保存账号一键秒切，或授权新 Google 账号：",
                choices,
                0,
                False,
            )
            if not ok or not picked:
                return
            if picked == logout_opt:
                w = SubprocessStreamWorker(["logout"])
                w.finished_ok.connect(lambda _: (self.log("🚪 已退出当前 Google 账号。"), self.refresh_auth_status()))
                self._launch_worker(w)
                return
            if picked != add_opt:
                target_email = picked.replace("  (当前)", "").strip()
                self.log(f"🔄 正在切换到 Google 账号：{target_email} ...")
                w = SubprocessStreamWorker(["switch_account", target_email])
                w.finished_ok.connect(
                    lambda _: (
                        self.log(f"✅ 已切换至 Google 账号：{target_email}"),
                        self.refresh_auth_status(),
                    )
                )
                w.failed.connect(lambda e: QMessageBox.warning(self, "切换失败", e))
                self._launch_worker(w)
                return
        self._begin_new_oauth_flow()

    def _begin_new_oauth_flow(self):
        def _get_url():
            res = subprocess.run(
                build_bridge_cmd("colab", ["auth_url"]),
                capture_output=True,
                text=True,
                encoding="utf-8",
                **_SUBPROC_KWARGS,
            )
            if res.returncode != 0:
                raise RuntimeError((res.stderr or res.stdout or "auth_url 失败").strip())
            return json.loads(res.stdout.strip().splitlines()[-1])["url"]

        w = CallableWorker(_get_url)
        w.succeeded.connect(self._prompt_oauth_code)
        w.failed.connect(lambda e: QMessageBox.warning(self, "授权失败", e))
        self._launch_worker(w)

    def _prompt_oauth_code(self, url: str):
        open_path_in_os(url)
        from PySide6.QtWidgets import QInputDialog

        code, ok = QInputDialog.getText(
            self,
            "Google 账号授权",
            "已在浏览器打开 Google 账号选择与授权页（已强制弹出换号界面）：\n"
            "请选择您要切换的 Google 账号 → 点击允许 → 复制页面上显示的授权码粘贴到下方：",
        )
        if not ok or not code.strip():
            return
        w = SubprocessStreamWorker(["auth_code", code.strip()])
        w.finished_ok.connect(
            lambda out: (
                self.log(f"✅ Google 账号绑定/切换成功！({out.strip().splitlines()[-1]})"),
                self.refresh_auth_status(),
            )
        )
        w.failed.connect(lambda e: QMessageBox.warning(self, "绑定 / 换号失败", e))
        self._launch_worker(w)

    def start_wake_t4(self):
        self.btn_wake_t4.setEnabled(False)
        self.log("🚀 开始尝试免网页唤醒免费 T4 实例并部署 EasyColab-T4 Studio...")
        w = SubprocessStreamWorker(["wake_t4", "--app-py", str(SERVER_PY)])
        w.log_line.connect(self.log)
        w.finished_ok.connect(self._on_wake_t4_ok)
        w.failed.connect(self._on_wake_t4_fail)
        self._launch_worker(w)

    def _on_wake_t4_ok(self, url: str):
        self.btn_wake_t4.setEnabled(True)
        if url.startswith("http"):
            self.url_input.setText(url)
            self._save_settings()
            self.log(f"✅ T4 唤醒成功！公网链接：{url}")
            self.connect_gradio()
        else:
            self.log("⚠️ 未获取到 gradio.live 链接，请查看上方日志。")

    def _on_wake_t4_fail(self, err: str):
        self.btn_wake_t4.setEnabled(True)
        self.log(f"❌ 免网页唤醒 T4 失败：{err}")
        QMessageBox.information(
            self,
            "请使用网页端备选方案",
            f"免网页直连返回：\n{err}\n\n"
            "💡 免费版 Colab 若拦截无网页 API 分配，请点击左侧「📒 打开 Colab 网页端」，"
            "上传「EasyColab_T4_Server.ipynb」并选 T4 GPU 全部运行，再把生成的 gradio.live 链接粘贴到左侧连接即可！",
        )

    def stop_all_colab(self, auto_triggered: bool = False):
        if self.active_node == "kaggle":
            if self.client is not None:
                msg_prefix = "⏰ 已因闲置达到设定时间，正在自动关闭 Kaggle 远端服务以节省额度..." if auto_triggered else "🛑 正在下发 Kaggle 远端关机指令..."
                self.log(msg_prefix)
                cli = self.client

                def _shutdown():
                    return cli.predict(api_name="/shutdown_server")

                def _done(res):
                    self.client = None
                    self.conn_state_lbl.setText(
                        "⚪ 已自动下发 Kaggle 关机释放指令" if auto_triggered else "⚪ 已下发 Kaggle 关机释放指令"
                    )
                    self.conn_state_lbl.setStyleSheet("color: #f59e0b;")
                    self.log(f"✅ {res}")

                def _err(e):
                    self.client = None
                    self.conn_state_lbl.setText("⚪ 已断开 Kaggle 连接（请确认网页 Session 状态）")
                    self.conn_state_lbl.setStyleSheet("color: #f59e0b;")
                    self.log(f"⚠️ Kaggle 远端关机反馈: {e}")

                w = CallableWorker(_shutdown)
                w.succeeded.connect(_done)
                w.failed.connect(_err)
                self._launch_worker(w)
                return

            self.conn_state_lbl.setText("⚪ 已断开 Kaggle 连接（请在网页控制台停止计费）")
            self.conn_state_lbl.setStyleSheet("color: #f59e0b;")
            if auto_triggered:
                self.log("⏰ 闲置超时且当前未连接远端隧道，如 Kaggle 网页仍在运行请手动点 Stop Session。")
            else:
                ans = QMessageBox.question(
                    self,
                    "停止 Kaggle 会话提示",
                    "当前未连接 Kaggle 云端隧道，无法远程下发关机指令。\n\n"
                    "若 Kaggle 网页会话仍在运行，请在控制台点击「Stop Session」以免消耗每周 30 小时额度。\n是否现在打开您的 Kaggle 控制台？",
                    QMessageBox.Yes | QMessageBox.No,
                )
                if ans == QMessageBox.Yes:
                    self.open_kaggle_web()
            return

        if self.active_node in ("modelscope", "amd_radeon"):
            is_amd = self.active_node == "amd_radeon"
            plat_name = "AMD Radeon Cloud" if is_amd else "魔搭"
            plat_url = DEFAULT_AMD_RADEON_URL if is_amd else DEFAULT_MODELSCOPE_URL
            if self.client is not None:
                msg_prefix = f"⏰ 已因闲置达到设定时间，正在自动关闭{plat_name}远端服务以节省额度..." if auto_triggered else f"🛑 正在下发{plat_name}远端关机指令..."
                self.log(msg_prefix)
                cli = self.client

                def _ms_shutdown():
                    return cli.predict(api_name="/shutdown_server")

                def _ms_done(res):
                    self.client = None
                    self.conn_state_lbl.setText(f"⚪ 已停止{plat_name}服务（请同步在网页端停止实例）")
                    self.conn_state_lbl.setStyleSheet("color: #f59e0b;")
                    self.log(f"✅ {res}")

                def _ms_err(e):
                    self.client = None
                    self.conn_state_lbl.setText(f"⚪ 已断开{plat_name}连接（请在网页端停止实例）")
                    self.conn_state_lbl.setStyleSheet("color: #f59e0b;")
                    self.log(f"⚠️ {plat_name}远端关机反馈: {e}")

                w = CallableWorker(_ms_shutdown)
                w.succeeded.connect(_ms_done)
                w.failed.connect(_ms_err)
                self._launch_worker(w)
                return

            self.conn_state_lbl.setText(f"⚪ 已断开{plat_name}连接（请在网页端停止实例）")
            self.conn_state_lbl.setStyleSheet("color: #f59e0b;")
            if not auto_triggered:
                ans = QMessageBox.question(
                    self,
                    f"停止{plat_name}实例提示",
                    f"请记得回到 {plat_name} 网页控制台停止实例以彻底释放算力额度。\n是否现在打开 {plat_name} 控制台？",
                    QMessageBox.Yes | QMessageBox.No,
                )
                if ans == QMessageBox.Yes:
                    open_path_in_os(plat_url)
            return

        if self.active_node == "custom":
            self.client = None
            self.conn_state_lbl.setText("⚪ 已断开自定义节点连接")
            self.conn_state_lbl.setStyleSheet("color: #f59e0b;")
            self.log("⚪ 已断开自定义节点客户端连接。")
            return

        self.log("🛑 正在释放所有 Colab 实例...")
        w = SubprocessStreamWorker(["stop_all"])

        def _on_stopped(out: str):
            self.client = None
            if auto_triggered:
                self.conn_state_lbl.setText("⚪ 已因闲置自动释放实例")
                self.conn_state_lbl.setStyleSheet("color: #f59e0b;")
            else:
                self.conn_state_lbl.setText("⚪ 已手动停止并释放实例")
                self.conn_state_lbl.setStyleSheet("color: #f59e0b;")
            self.log(f"✅ 已释放 Colab 实例: {out}")
            self.refresh_auth_status()

        w.finished_ok.connect(_on_stopped)
        w.failed.connect(lambda e: self.log(f"❌ 释放失败: {e}"))
        self._launch_worker(w)

    # ------------------------------------------------------------------
    # Gradio 客户端连接与任务调用
    # ------------------------------------------------------------------
    def connect_gradio(self):
        url = self.url_input.text().strip()
        if not url.startswith("http"):
            QMessageBox.warning(self, "地址无效", "请先输入有效的公网链接（如 https://rc-xxxx.radeon.firstdg.ai、trycloudflare.com 或 gradio.live）！")
            return
        self._save_settings()
        self.btn_connect.setEnabled(False)
        self.conn_state_lbl.setText("⏳ 正在连接云端 T4 服务端...")

        def _do_connect():
            from gradio_client import Client

            c = Client(url, verbose=False)
            status = c.predict(api_name="/get_status")
            return c, status

        w = CallableWorker(_do_connect)
        w.succeeded.connect(self._on_connect_ok)
        w.failed.connect(self._on_connect_fail)
        self._launch_worker(w)

    def _on_connect_ok(self, res):
        self.btn_connect.setEnabled(True)
        self.client, status = res
        self.gradio_url = self.url_input.text().strip()
        self.node_urls[self.active_node] = self.gradio_url
        self._save_settings()
        self.touch_activity()
        self.conn_state_lbl.setText(f"🟢 已连接 {self._node_display_name()}")
        self.conn_state_lbl.setStyleSheet("color: #22c55e;")
        self.log(f"✅ 成功连接到 [{self._node_display_name()}] {self.gradio_url}\n{status}")
        self._sync_remote_idle_timeout()

    def _on_connect_fail(self, err: str):
        self.btn_connect.setEnabled(True)
        self.client = None
        self.conn_state_lbl.setText("🔴 连接失败，请确认 Colab 第 5 步正在运行")
        self.conn_state_lbl.setStyleSheet("color: #ef4444;")
        self.log(f"❌ 连接失败：{err}")

    def open_webui_browser(self):
        u = self.url_input.text().strip()
        if u.startswith("http"):
            open_path_in_os(u)

    def _require_client(self) -> bool:
        if self.client is None:
            QMessageBox.warning(self, "未连接", "请先在左侧「一键唤醒免费 T4」或粘贴 gradio.live 链接并点击「连接服务」！")
            return False
        self.touch_activity()
        return True

    def unload_remote_vram(self):
        if not self._require_client():
            return
        self.log("🧹 正在通知云端释放 T4 显存...")
        w = CallableWorker(lambda: self.client.predict(api_name="/unload_vram"))
        w.succeeded.connect(lambda r: self.log(f"🧹 {r[0]}"))
        w.failed.connect(lambda e: self.log(f"❌ 释放失败：{e}"))
        self._launch_worker(w)

    # --- 生图 ---
    def _stop_img_progress_stream(self):
        pw = getattr(self, "_img_progress_worker", None)
        if pw is not None:
            pw.stop()
            self._img_progress_worker = None

    def _on_img_progress_event(self, snap: dict):
        if not isinstance(snap, dict):
            return
        pct = int(snap.get("percent") or 0)
        detail = (snap.get("detail") or "").strip()
        elapsed = snap.get("elapsed_sec")
        if detail:
            suffix = f" · {elapsed:.0f}s" if isinstance(elapsed, (int, float)) and elapsed > 0 else ""
            self.img_progress_lbl.setText(f"{detail}{suffix}")
            self._img_last_detail = detail
        self.img_progress_bar.setValue(max(0, min(100, pct)))

    def _stop_img_busy_timer(self):
        t = getattr(self, "_img_busy_timer", None)
        if t is not None:
            t.stop()
        self._stop_img_progress_stream()
        self.img_progress_bar.setVisible(False)
        self.img_progress_lbl.setVisible(False)
        self.btn_gen_img.setText("✨ 一键生成图片")
        self.btn_gen_img.setEnabled(True)

    def run_generate_image(self):
        if not self._require_client():
            return
        prompt = self.img_prompt.toPlainText().strip()
        if not prompt:
            QMessageBox.warning(self, "提示", "请先输入画面提示词！")
            return
        self.btn_gen_img.setEnabled(False)
        self._img_t0 = time.time()
        self._img_last_detail = ""
        self.img_progress_bar.setValue(3)
        self.img_progress_bar.setVisible(True)
        self.img_progress_lbl.setText("正在连接云端并准备推理...")
        self.img_progress_lbl.setVisible(True)
        self.btn_gen_img.setText("⏳ 云端加载/生图中 (0s)...")
        if getattr(self, "_img_busy_timer", None) is None:
            self._img_busy_timer = QTimer(self)
            self._img_busy_timer.setInterval(1000)

            def _tick_btn():
                sec = int(time.time() - self._img_t0)
                det = getattr(self, "_img_last_detail", "")
                if det:
                    self.btn_gen_img.setText(f"⏳ {det[:28]} ({sec}s)")
                else:
                    self.btn_gen_img.setText(f"⏳ 云端加载/生图中 ({sec}s，首次下模型约 2~8 分钟)...")

            self._img_busy_timer.timeout.connect(_tick_btn)
        self._img_busy_timer.start()

        base_url = (self.gradio_url or self.url_input.text().strip()).rstrip("/")
        if base_url.startswith("http"):
            self._stop_img_progress_stream()
            pw = ProgressStreamWorker(base_url)
            pw.progress_update.connect(self._on_img_progress_event)
            self._img_progress_worker = pw
            self._launch_worker(pw)

        self.log(f"🎨 开始生图：{self.img_model.currentText()}（实时进度已开启）...")

        model_key = self.img_model.currentData() or self.img_model.currentText()
        neg_txt = self.img_neg.text().strip()
        ratio_txt = self.img_ratio.currentText()
        steps_val = int(self.img_steps.value())
        cfg_val = float(self.img_cfg.value())
        rand_val = bool(self.img_rand.isChecked())
        args = (model_key, prompt, neg_txt, ratio_txt, steps_val, cfg_val, 42, rand_val)

        def _task():
            # 优先走原生 /ec/generate_image HTTP 接口（避开 Gradio 队列偶发 404）；旧版服务端自动回退 gradio_client
            if base_url.startswith("http"):
                try:
                    import requests

                    resp = requests.post(
                        f"{base_url}/ec/generate_image",
                        json={
                            "model_label": model_key,
                            "prompt": prompt,
                            "neg_prompt": neg_txt,
                            "ratio_label": ratio_txt,
                            "steps": steps_val,
                            "cfg_scale": cfg_val,
                            "seed": 42,
                            "randomize_seed": rand_val,
                        },
                        timeout=1800,
                    )
                    if resp.status_code == 200:
                        j = resp.json()
                        if j.get("ok") and j.get("artifact_url"):
                            art_url = f"{base_url}{j['artifact_url']}"
                            saved = copy_gradio_file(art_url, LOCAL_IMG_DIR, "img", ".png")
                            return saved, j.get("log") or "✅ 生图完成！"
                    elif resp.status_code not in (404, 405):
                        j = resp.json() if "json" in (resp.headers.get("content-type") or "") else {}
                        raise RuntimeError(j.get("error") or f"HTTP {resp.status_code}: {resp.text[:400]}")
                except RuntimeError:
                    raise
                except Exception:
                    pass

            out_img, log_txt, seed, _ = self.client.predict(*args, api_name="/generate_image")
            saved = copy_gradio_file(out_img, LOCAL_IMG_DIR, "img", ".png")
            return saved, log_txt

        w = CallableWorker(_task)
        w.succeeded.connect(self._on_img_done)
        w.failed.connect(self._on_img_failed)
        self._launch_worker(w)

    def _on_img_failed(self, e):
        self._stop_img_busy_timer()
        self.log(f"❌ 生图失败：{e}")
        # 异步拉取云端完整日志（含 traceback），绝不在 Qt 主线程同步阻塞
        if self.client is not None:
            self.fetch_remote_log()

    def _on_img_done(self, res):
        self._stop_img_busy_timer()
        saved, log_txt = res
        self.log(log_txt)
        if saved and saved.exists():
            self.last_img_path = saved
            pix = QPixmap(str(saved)).scaled(
                self.img_preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            self.img_preview.setPixmap(pix)
            self.refresh_history_list()
            try:
                if saved.parent != LOCAL_IMG_DIR:
                    self.log(f"ℹ️ 成片已存到备用目录（目标目录不可写）：{saved}")
                else:
                    self.log(f"💾 已保存到本机：{saved}")
            except Exception:
                pass

    def send_image_to_i2v(self):
        if not self.last_img_path or not self.last_img_path.exists():
            QMessageBox.information(self, "提示", "请先生成一张图片！")
            return
        i2v_idx = self.vid_model.findData(VIDEO_MODEL_SPECS["ltx_i2v"]["api_key"])
        if i2v_idx < 0:
            QMessageBox.warning(self, "当前节点不支持", "当前所选算力节点未开启图生视频 (I2V)。")
            return
        self.vid_model.setCurrentIndex(i2v_idx)
        self.vid_init_path.setText(str(self.last_img_path))
        self.tabs.setCurrentIndex(1)
        self.log(f"➡️ 已将图片 {self.last_img_path.name} 填入图生视频首帧")

    # --- 视频 ---
    def run_generate_video(self):
        if not self._require_client():
            return
        prompt = self.vid_prompt.toPlainText().strip()
        if not prompt:
            QMessageBox.warning(self, "提示", "请先输入视频提示词！")
            return
        from gradio_client import handle_file

        is_i2v = (self.vid_model.currentData() or self.vid_model.currentText()) == VIDEO_MODEL_SPECS["ltx_i2v"]["api_key"]
        init_path = self.vid_init_path.text().strip()
        init_arg = handle_file(init_path) if (is_i2v and init_path and os.path.isfile(init_path)) else None
        if is_i2v and init_arg is None:
            QMessageBox.warning(self, "提示", "图生视频 (I2V) 模式请先选择首帧图片！")
            return

        self.btn_gen_vid.setEnabled(False)
        self.log(f"🎬 开始生成视频：{self.vid_model.currentText()}（{self._node_display_name()} 约需 1~4 分钟）...")

        args = (
            self.vid_model.currentData() or self.vid_model.currentText(),
            prompt,
            self.vid_neg.text().strip(),
            init_arg,
            self.vid_res.currentText(),
            int(self.vid_frames.value()),
            int(self.vid_steps.value()),
            float(self.vid_cfg.value()),
            int(self.vid_fps.value()),
            42,
            True,
        )

        def _task():
            out_vid, log_txt, seed, _ = self.client.predict(*args, api_name="/generate_video")
            saved = copy_gradio_file(out_vid, LOCAL_VID_DIR, "vid", ".mp4")
            return saved, log_txt

        w = CallableWorker(_task)
        w.succeeded.connect(self._on_vid_done)
        w.failed.connect(lambda e: (self.btn_gen_vid.setEnabled(True), self.log(f"❌ 视频生成失败：{e}")))
        self._launch_worker(w)

    def _on_vid_done(self, res):
        self.btn_gen_vid.setEnabled(True)
        saved, log_txt = res
        self.log(log_txt)
        if saved and saved.exists():
            self.last_vid_path = saved
            self.vid_out_lbl.setText(f"✅ 已保存至本机：{saved}")
            self.btn_play_vid.setEnabled(True)
            self.btn_send_vid_mux.setEnabled(True)
            self.refresh_history_list()

    def send_video_to_mux(self):
        if self.last_vid_path and self.last_vid_path.exists():
            self.mux_vid_path.setText(str(self.last_vid_path))
            self.tabs.setCurrentIndex(3)

    # --- 语音 ---
    def run_edge_tts(self):
        if not self._require_client():
            return
        txt = self.edge_text.toPlainText().strip()
        if not txt:
            return
        self.btn_edge.setEnabled(False)
        self.log("⚡ 正在生成 Edge-TTS 主播配音...")

        def _task():
            out_aud, log_txt, _ = self.client.predict(
                txt, self.edge_voice.currentText(), int(self.edge_rate.value()), 0, api_name="/generate_edge_tts"
            )
            saved = copy_gradio_file(out_aud, LOCAL_AUD_DIR, "edge", ".mp3")
            return saved, log_txt

        w = CallableWorker(_task)
        w.succeeded.connect(lambda r: (self.btn_edge.setEnabled(True), self._on_aud_done(r)))
        w.failed.connect(lambda e: (self.btn_edge.setEnabled(True), self.log(f"❌ 配音失败：{e}")))
        self._launch_worker(w)

    def run_f5_tts(self):
        if not self._require_client():
            return
        ref_p = self.f5_ref_path.text().strip()
        gen_t = self.f5_gen_text.toPlainText().strip()
        if not ref_p or not os.path.isfile(ref_p) or not gen_t:
            QMessageBox.warning(self, "提示", "请先选择参考音频并输入合成台词！")
            return
        from gradio_client import handle_file

        self.btn_f5.setEnabled(False)
        self.log("🎙️ 正在使用 F5-TTS 克隆声音并合成...")

        def _task():
            out_aud, log_txt, _, _ = self.client.predict(
                handle_file(ref_p),
                self.f5_ref_text.text().strip(),
                gen_t,
                1.0,
                False,
                42,
                True,
                api_name="/generate_f5_tts",
            )
            saved = copy_gradio_file(out_aud, LOCAL_AUD_DIR, "f5", ".wav")
            return saved, log_txt

        w = CallableWorker(_task)
        w.succeeded.connect(lambda r: (self.btn_f5.setEnabled(True), self._on_aud_done(r)))
        w.failed.connect(lambda e: (self.btn_f5.setEnabled(True), self.log(f"❌ 声音克隆失败：{e}")))
        self._launch_worker(w)

    def run_gpt_sovits(self):
        if not self._require_client():
            return
        ref_p = self.gsv_ref_path.text().strip()
        gen_t = self.gsv_gen_text.toPlainText().strip()
        if not ref_p or not os.path.isfile(ref_p) or not gen_t:
            QMessageBox.warning(self, "提示", "请先选择参考音频并输入合成台词！")
            return
        from gradio_client import handle_file

        self.btn_gsv.setEnabled(False)
        self.log("🎭 正在使用 GPT-SoVITS 克隆合成（首次需拉取仓库与权重，约 1~2 分钟）...")

        def _task():
            out_aud, log_txt, _ = self.client.predict(
                handle_file(ref_p),
                self.gsv_prompt_text.text().strip(),
                self.gsv_prompt_lang.currentText(),
                gen_t,
                self.gsv_text_lang.currentText(),
                1.0,
                api_name="/generate_gpt_sovits",
            )
            saved = copy_gradio_file(out_aud, LOCAL_AUD_DIR, "gsv", ".wav")
            return saved, log_txt

        w = CallableWorker(_task)
        w.succeeded.connect(lambda r: (self.btn_gsv.setEnabled(True), self._on_aud_done(r)))
        w.failed.connect(lambda e: (self.btn_gsv.setEnabled(True), self.log(f"❌ GPT-SoVITS 克隆失败：{e}")))
        self._launch_worker(w)

    def run_indextts2(self):
        if not self._require_client():
            return
        ref_p = self.idx_ref_path.text().strip()
        gen_t = self.idx_gen_text.toPlainText().strip()
        if not ref_p or not os.path.isfile(ref_p) or not gen_t:
            QMessageBox.warning(self, "提示", "请先选择参考音频并输入合成台词！")
            return
        from gradio_client import handle_file

        self.btn_indextts.setEnabled(False)
        self.log("🎯 正在使用 IndexTTS-2 按需加载并合成高自然度语音...")

        def _task():
            out_aud, log_txt, _ = self.client.predict(
                handle_file(ref_p),
                gen_t,
                self.idx_emo_text.text().strip(),
                api_name="/generate_indextts2",
            )
            saved = copy_gradio_file(out_aud, LOCAL_AUD_DIR, "indextts2", ".wav")
            return saved, log_txt

        w = CallableWorker(_task)
        w.succeeded.connect(lambda r: (self.btn_indextts.setEnabled(True), self._on_aud_done(r)))
        w.failed.connect(lambda e: (self.btn_indextts.setEnabled(True), self.log(f"❌ IndexTTS-2 合成失败：{e}")))
        self._launch_worker(w)

    def run_cosyvoice2(self):
        if not self._require_client():
            return
        ref_p = self.cv_ref_path.text().strip()
        gen_t = self.cv_gen_text.toPlainText().strip()
        if not ref_p or not os.path.isfile(ref_p) or not gen_t:
            QMessageBox.warning(self, "提示", "请先选择参考音频并输入合成台词！")
            return
        from gradio_client import handle_file

        self.btn_cosyvoice.setEnabled(False)
        self.log("🗣️ 正在使用 CosyVoice 2 按需加载并合成语音...")

        def _task():
            out_aud, log_txt, _ = self.client.predict(
                handle_file(ref_p),
                self.cv_prompt_text.text().strip(),
                gen_t,
                self.cv_instruct_text.text().strip(),
                float(self.cv_speed.value()),
                api_name="/generate_cosyvoice2",
            )
            saved = copy_gradio_file(out_aud, LOCAL_AUD_DIR, "cosyvoice2", ".wav")
            return saved, log_txt

        w = CallableWorker(_task)
        w.succeeded.connect(lambda r: (self.btn_cosyvoice.setEnabled(True), self._on_aud_done(r)))
        w.failed.connect(lambda e: (self.btn_cosyvoice.setEnabled(True), self.log(f"❌ CosyVoice 2 合成失败：{e}")))
        self._launch_worker(w)

    def _on_aud_done(self, res):
        saved, log_txt = res
        self.log(log_txt)
        if saved and saved.exists():
            self.last_aud_path = saved
            self.aud_out_lbl.setText(f"✅ 已保存至本机：{saved}")
            self.btn_play_aud.setEnabled(True)
            self.btn_send_aud_mux.setEnabled(True)
            self.refresh_history_list()

    def send_audio_to_mux(self):
        if self.last_aud_path and self.last_aud_path.exists():
            self.mux_voice_path.setText(str(self.last_aud_path))
            self.tabs.setCurrentIndex(3)

    # --- 音视频合成 ---
    def run_mux_av(self):
        if not self._require_client():
            return
        vp = self.mux_vid_path.text().strip()
        ap = self.mux_voice_path.text().strip()
        bp = self.mux_bgm_path.text().strip()
        if not vp or not os.path.isfile(vp):
            QMessageBox.warning(self, "提示", "请选择有效的视频文件！")
            return
        if (not ap or not os.path.isfile(ap)) and (not bp or not os.path.isfile(bp)):
            QMessageBox.warning(self, "提示", "请至少选择一条人声配音或背景音乐！")
            return
        from gradio_client import handle_file

        self.btn_mux.setEnabled(False)
        self.log("🎞️ 正在云端合成有声视频 MP4...")

        def _task():
            out_mux, log_txt = self.client.predict(
                handle_file(vp),
                handle_file(ap) if (ap and os.path.isfile(ap)) else None,
                handle_file(bp) if (bp and os.path.isfile(bp)) else None,
                float(self.mux_vvol.value()),
                float(self.mux_bvol.value()),
                bool(self.mux_loop.isChecked()),
                api_name="/mux_video_audio",
            )
            saved = copy_gradio_file(out_mux, LOCAL_MUX_DIR, "final_av", ".mp4")
            return saved, log_txt

        w = CallableWorker(_task)
        w.succeeded.connect(self._on_mux_done)
        w.failed.connect(lambda e: (self.btn_mux.setEnabled(True), self.log(f"❌ 合成失败：{e}")))
        self._launch_worker(w)

    def _on_mux_done(self, res):
        self.btn_mux.setEnabled(True)
        saved, log_txt = res
        self.log(log_txt)
        if saved and saved.exists():
            self.last_mux_path = saved
            self.mux_out_lbl.setText(f"✅ 有声成品已保存：{saved}")
            self.btn_play_mux.setEnabled(True)
            self.refresh_history_list()


def main():
    app = QApplication(sys.argv)
    win = EasyColabT4Desktop()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
