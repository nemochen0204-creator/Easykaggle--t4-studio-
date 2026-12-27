#!/usr/bin/env python3
"""
EasyColab-T4 Studio — 专为 Google Colab 免费 T4 (15GB 显存 / 12.7GB 内存) 打造的多模态 AI 傻瓜创作工作台
集成：
  1. AI 生图：Z-Image-Turbo (4-bit 中文强模型) / RealVisXL V5.0 Lightning (写实极速) / Animagine XL 4.0 (二次元)
  2. AI 视频：Wan2.1-T2V-1.3B (中文文生视频) / LTX-Video 2B (文生视频 + 首帧图生视频)
  3. AI 语音：F5-TTS (3~10秒零样本中英文声音克隆) / Edge-TTS (0显存中英文主播配音)
  4. 音视频合成：一键将无声 AI 视频 + 配音 + 背景音乐合成为有声 MP4
"""

import asyncio
import functools
import gc
import glob
import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import psutil
import torch
import gradio as gr
from PIL import Image

# ==============================================================================
# 基础目录与环境变量配置
# ==============================================================================
USE_DRIVE = os.path.isdir("/content/drive/MyDrive")
IS_KAGGLE = os.path.isdir("/kaggle/working")
IS_MODELSCOPE = (
    os.path.isdir("/mnt/workspace")
    or bool(os.environ.get("MODELSCOPE_ENVIRONMENT"))
    or bool(os.environ.get("DSW_INSTANCE_ID"))
)
IS_RADEON_CLOUD = (not IS_MODELSCOPE) and os.path.isdir("/workspace") and (
    os.path.exists("/var/run/secrets/frp-self-service/install") or bool(os.environ.get("FRP_BROKER_URL"))
)
IS_ROCM = bool(getattr(torch.version, "hip", None))
# Google Drive FUSE 不支持 hf_transfer 多线程随机写入，容易写出损坏的 safetensors (header too large)
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0" if USE_DRIVE else os.environ.get("HF_HUB_ENABLE_HF_TRANSFER", "1")
if IS_MODELSCOPE or IS_RADEON_CLOUD or IS_ROCM:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
if not IS_ROCM:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

DRIVE_BASE = "/content/drive/MyDrive/EasyColab_T4"
BASE_DIR = (
    DRIVE_BASE
    if USE_DRIVE
    else (
        "/kaggle/working/EasyColab_T4"
        if IS_KAGGLE
        else (
            "/mnt/workspace/EasyColab_T4"
            if IS_MODELSCOPE
            else ("/workspace/EasyColab_T4" if IS_RADEON_CLOUD else os.path.abspath("./EasyColab_T4_Data"))
        )
    )
)
GPT_SOVITS_DIR = os.path.join(BASE_DIR, "GPT-SoVITS")
INDEXTTS_DIR = os.path.join(BASE_DIR, "index-tts")
COSYVOICE_DIR = os.path.join(BASE_DIR, "CosyVoice")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
IMG_DIR = os.path.join(OUTPUT_DIR, "images")
VID_DIR = os.path.join(OUTPUT_DIR, "videos")
AUD_DIR = os.path.join(OUTPUT_DIR, "audio")
MUX_DIR = os.path.join(OUTPUT_DIR, "muxed")

for _d in (OUTPUT_DIR, IMG_DIR, VID_DIR, AUD_DIR, MUX_DIR):
    os.makedirs(_d, exist_ok=True)

# 远端持久化日志：Colab 的 stdout 会被隧道吞掉，桌面端拿不到 traceback。
# 这里把关键事件写入磁盘，并通过 /get_recent_log 接口让桌面端随时拉取。
# 固定写到 /content、/kaggle/working 或 /mnt/workspace 根目录，避免 cwd 漂移。
LOG_FILE = (
    "/content/app.log"
    if os.path.isdir("/content")
    else (
        "/kaggle/working/app.log"
        if IS_KAGGLE
        else (
            "/mnt/workspace/app.log"
            if IS_MODELSCOPE
            else ("/workspace/app.log" if IS_RADEON_CLOUD else os.path.join(BASE_DIR, "app.log"))
        )
    )
)
try:
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
except Exception:
    pass


def _log_line(msg: str) -> None:
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")
    except Exception:
        pass


def get_recent_log(lines: int = 120) -> str:
    """供桌面端拉取远端运行日志（含完整 traceback）。"""
    try:
        with open(LOG_FILE, "r", encoding="utf-8", errors="replace") as f:
            content = f.readlines()
    except Exception as e:
        return f"(无法读取远端日志: {e})"
    tail = content[-int(lines):]
    return "".join(tail) if tail else "(远端日志为空)"


# ==============================================================================
# 实时任务进度状态（供 /ec/progress 与 /ec/events SSE 实时推流，消除盲等）
# ==============================================================================
_SERVER_START_TS = time.time()
_PROGRESS_LOCK = threading.Lock()
_PROGRESS_STATE: Dict[str, Any] = {
    "active": False,
    "task_id": 0,
    "phase": "idle",
    "model": "",
    "step": 0,
    "total_steps": 0,
    "percent": 0,
    "download_mb": 0.0,
    "detail": "空闲",
    "started_at": 0.0,
    "updated_at": time.time(),
}


def _set_progress(
    *,
    active: Optional[bool] = None,
    task_id: Optional[int] = None,
    phase: Optional[str] = None,
    model: Optional[str] = None,
    step: Optional[int] = None,
    total_steps: Optional[int] = None,
    percent: Optional[int] = None,
    download_mb: Optional[float] = None,
    detail: Optional[str] = None,
    started_at: Optional[float] = None,
) -> None:
    with _PROGRESS_LOCK:
        if active is not None:
            _PROGRESS_STATE["active"] = bool(active)
        if task_id is not None:
            _PROGRESS_STATE["task_id"] = int(task_id)
        if phase is not None:
            _PROGRESS_STATE["phase"] = str(phase)
        if model is not None:
            _PROGRESS_STATE["model"] = str(model)
        if step is not None:
            _PROGRESS_STATE["step"] = int(step)
        if total_steps is not None:
            _PROGRESS_STATE["total_steps"] = int(total_steps)
        if percent is not None:
            _PROGRESS_STATE["percent"] = max(0, min(100, int(percent)))
        if download_mb is not None:
            _PROGRESS_STATE["download_mb"] = round(float(download_mb), 1)
        if detail is not None:
            _PROGRESS_STATE["detail"] = str(detail)
        if started_at is not None:
            _PROGRESS_STATE["started_at"] = float(started_at)
        _PROGRESS_STATE["updated_at"] = time.time()


def _get_progress_snapshot() -> Dict[str, Any]:
    with _PROGRESS_LOCK:
        snap = dict(_PROGRESS_STATE)
    if snap.get("active") and snap.get("started_at"):
        snap["elapsed_sec"] = round(max(0.0, time.time() - float(snap["started_at"])), 1)
    else:
        snap["elapsed_sec"] = 0.0
    return snap


def _hf_cache_dir_bytes() -> int:
    roots = []
    for cand in (
        os.environ.get("HF_HUB_CACHE"),
        os.path.join(os.environ.get("HF_HOME", ""), "hub") if os.environ.get("HF_HOME") else "",
        os.path.expanduser("~/.cache/huggingface/hub"),
    ):
        if cand and os.path.isdir(cand) and cand not in roots:
            roots.append(cand)
    total = 0
    for root in roots:
        for dirpath, _dirnames, filenames in os.walk(root):
            for fn in filenames:
                try:
                    total += os.path.getsize(os.path.join(dirpath, fn))
                except OSError:
                    pass
    return total


@contextmanager
def _watch_download_progress(model_label: str):
    """模型下载/加载期间每 1.2 秒统计缓存新增字节数，实时推送到 /ec/events。"""
    stop_ev = threading.Event()
    base_bytes = _hf_cache_dir_bytes()

    def _poll():
        while not stop_ev.wait(1.2):
            cur = _hf_cache_dir_bytes()
            delta_mb = max(0.0, (cur - base_bytes) / (1024 * 1024))
            if delta_mb >= 1.0:
                size_str = f"{delta_mb / 1024:.2f} GB" if delta_mb >= 1024 else f"{delta_mb:.0f} MB"
                _set_progress(
                    phase="downloading",
                    download_mb=delta_mb,
                    percent=min(32, 8 + int(delta_mb / 250)),
                    detail=f"正在下载/加载 {model_label}（已落盘 +{size_str}）",
                )

    t = threading.Thread(target=_poll, daemon=True)
    t.start()
    try:
        yield
    finally:
        stop_ev.set()


def _timestamp_name(prefix: str, ext: str) -> str:
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.{ext.lstrip('.')}"


def _gpu_total_vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    try:
        return torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    except Exception:
        return 0.0


def _is_high_vram() -> bool:
    """大显存环境（如魔搭 AMD 192G / Radeon PRO 48G / A100 80G）：可直接满血 BF16 常驻，无需 4-bit 或 CPU offload。"""
    return _gpu_total_vram_gb() >= 46.0


def _use_full_bf16() -> bool:
    """AMD ROCm（避免 bitsandbytes/sdnq 兼容坑）或 >=48GB 大显存优先走原生满血 BF16。"""
    return IS_ROCM or _is_high_vram()


def _is_turing_or_older() -> bool:
    if IS_ROCM:
        return False  # AMD MI300X / CDNA3 原生支持 hardware bfloat16
    if not torch.cuda.is_available():
        return True
    major, _ = torch.cuda.get_device_capability(0)
    return major < 8  # T4 is sm_75 (major=7), lacks native hardware bf16


def get_system_status_md() -> str:
    """获取实时 GPU 显存 / 系统内存 / 磁盘与当前加载模型状态"""
    vm = psutil.virtual_memory()
    ram_used = vm.used / (1024 ** 3)
    ram_total = vm.total / (1024 ** 3)
    disk = shutil.disk_usage(OUTPUT_DIR)
    disk_free = disk.free / (1024 ** 3)

    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        backend_tag = f"ROCm {torch.version.hip}" if IS_ROCM else f"CUDA {torch.version.cuda or ''}".strip()
        mode_tag = " · 满血 BF16" if _use_full_bf16() else ""
        if gpu_count > 1:
            parts = []
            for i in range(gpu_count):
                gname = torch.cuda.get_device_name(i)
                valloc = torch.cuda.memory_allocated(i) / (1024 ** 3)
                vtot = torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)
                parts.append(f"`GPU{i} {gname}: {valloc:.2f}/{vtot:.1f}GB`")
            gpu_line = f"**GPU (×{gpu_count} · {backend_tag}{mode_tag})**: " + " ｜ ".join(parts)
        else:
            gpu_name = torch.cuda.get_device_name(0)
            vram_alloc = torch.cuda.memory_allocated(0) / (1024 ** 3)
            vram_res = torch.cuda.memory_reserved(0) / (1024 ** 3)
            vram_total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            gpu_line = f"**GPU ({backend_tag}{mode_tag})**: `{gpu_name}` ｜ 显存占用: `{vram_alloc:.2f} / {vram_total:.1f} GB` (预留 `{vram_res:.2f} GB`)"
    else:
        gpu_line = "**GPU**: `未检测到 GPU（请在云端切换至 GPU / AMD ROCm 实例）`"

    loaded = MODEL_MANAGER.current_key or "未加载（空闲）"
    idle_tag = f"{_IDLE_TIMEOUT_MIN} 分钟" if _IDLE_TIMEOUT_MIN > 0 else "已关闭"
    drive_tag = (
        "已挂载 Google Drive 持久化"
        if USE_DRIVE
        else (
            "Kaggle 工作目录 (/kaggle/working · 桌面端自动回传本地)"
            if IS_KAGGLE
            else (
                "魔搭持久工作区 (/mnt/workspace · 桌面端自动回传本地)"
                if IS_MODELSCOPE
                else (
                    "Radeon Cloud 工作区 (/workspace · W7900D rc-tunnel)"
                    if IS_RADEON_CLOUD
                    else "本地临时目录（重开实例会清空）"
                )
            )
        )
    )
    return (
        f"{gpu_line}\n\n"
        f"**系统内存**: `{ram_used:.2f} / {ram_total:.1f} GB` ｜ "
        f"**可用磁盘**: `{disk_free:.1f} GB` ｜ "
        f"**当前常驻模型**: `{loaded}` ｜ "
        f"**存储**: `{drive_tag}` ｜ "
        f"**云端闲置关机**: `{idle_tag}`"
    )


# ==============================================================================
# 全局显存与模型管理器（切换模型时自动彻底释放显存与内存，防免费 T4 爆内存）
# ==============================================================================
def _audio_device() -> str:
    """多卡环境（如 Kaggle T4×2）把语音模型固定分配到 GPU1，与 GPU0 生图并行不抢显存。"""
    if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        return "cuda:1"
    return "cuda:0" if torch.cuda.is_available() else "cpu"


class T4ModelManager:
    def __init__(self):
        self.lock = threading.Lock()
        self.slots: Dict[str, Tuple[Optional[str], Any]] = {}

    @property
    def current_key(self) -> Optional[str]:
        keys = [k for k, _ in self.slots.values() if k]
        return " | ".join(keys) if keys else None

    def _unload_slot_unlocked(self, slot: str) -> Optional[str]:
        prev_key, pipe = self.slots.pop(slot, (None, None))
        if pipe is not None:
            try:
                if isinstance(pipe, subprocess.Popen):
                    pipe.terminate()
                    try:
                        pipe.wait(timeout=5)
                    except Exception:
                        pipe.kill()
            except Exception:
                pass
            del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        return prev_key

    def unload(self) -> str:
        with self.lock:
            released = []
            for slot in list(self.slots.keys()):
                pk = self._unload_slot_unlocked(slot)
                if pk:
                    released.append(pk)
            if released:
                return f"已释放模型 `{' | '.join(released)}` 并清空 GPU 显存与系统内存。"
            return "当前未加载模型，已执行显存垃圾回收。"

    def get_or_load(self, key: str, loader_fn, slot: str = "visual"):
        # 双卡 T4x2 或 >=48GB 大显存（如魔搭 AMD 192G）：视觉与语音分槽常驻，互不踢显存
        can_isolate = torch.cuda.is_available() and (torch.cuda.device_count() >= 2 or _is_high_vram())
        effective_slot = slot if can_isolate else "default"
        with self.lock:
            cur_key, cur_pipe = self.slots.get(effective_slot, (None, None))
            if cur_key == key and cur_pipe is not None:
                return cur_pipe
            if cur_pipe is not None:
                self._unload_slot_unlocked(effective_slot)
            pipe = loader_fn()
            self.slots[effective_slot] = (key, pipe)
            return pipe


MODEL_MANAGER = T4ModelManager()

_TASK_STATE_LOCK = threading.Lock()
_LAST_TASK_TS: float = time.time()
_ACTIVE_TASKS: int = 0
_IDLE_TIMEOUT_MIN: int = max(0, int(os.environ.get("EASYCOLAB_IDLE_MINUTES", "30") or "30"))
_WATCHDOG_STARTED: bool = False


@contextmanager
def _track_task():
    global _ACTIVE_TASKS, _LAST_TASK_TS
    with _TASK_STATE_LOCK:
        _ACTIVE_TASKS += 1
        _LAST_TASK_TS = time.time()
    try:
        yield
    finally:
        with _TASK_STATE_LOCK:
            _ACTIVE_TASKS = max(0, _ACTIVE_TASKS - 1)
            _LAST_TASK_TS = time.time()


def _track_task_fn(fn):
    @functools.wraps(fn)
    def _wrapper(*args, **kwargs):
        with _track_task():
            return fn(*args, **kwargs)

    return _wrapper


def set_idle_timeout(minutes: int) -> str:
    global _IDLE_TIMEOUT_MIN, _LAST_TASK_TS
    val = max(0, int(minutes))
    with _TASK_STATE_LOCK:
        _IDLE_TIMEOUT_MIN = val
        _LAST_TASK_TS = time.time()
    if val == 0:
        _log_line("⏸️ 云端独立看门狗已关闭")
        return "⏸️ 已关闭云端独立闲置自动关机。"
    _log_line(f"⏱️ 云端独立看门狗已同步为 {val} 分钟")
    return f"⏱️ 云端独立闲置自动关机已设为 {val} 分钟（断网/关软件也生效）。"


def _start_idle_watchdog() -> None:
    global _WATCHDOG_STARTED, _LAST_TASK_TS
    with _TASK_STATE_LOCK:
        if _WATCHDOG_STARTED:
            return
        _WATCHDOG_STARTED = True
        _LAST_TASK_TS = time.time()

    def _loop():
        while True:
            time.sleep(15)
            with _TASK_STATE_LOCK:
                timeout_min = _IDLE_TIMEOUT_MIN
                active = _ACTIVE_TASKS
                elapsed = time.time() - _LAST_TASK_TS
            if timeout_min > 0 and active == 0 and elapsed >= timeout_min * 60:
                _log_line(f"⏰ 云端独立看门狗触发：已连续闲置 {timeout_min} 分钟，自动关机释放算力！")
                shutdown_remote_server()
                return

    threading.Thread(target=_loop, daemon=True).start()


def shutdown_remote_server() -> str:
    """卸载全部显存并延时退出云端服务（配合桌面端闲置定时关闭 Kaggle 会话以节省额度）。"""
    _log_line("🛑 收到桌面端远端关机释放请求，正在卸载显存并准备退出...")
    MODEL_MANAGER.unload()

    def _delayed_exit():
        time.sleep(1.5)
        if IS_KAGGLE:
            try:
                subprocess.run(["pkill", "-9", "-f", "jupyter"], check=False)
            except Exception:
                pass
            try:
                os.kill(1, 15)
            except Exception:
                pass
        os._exit(0)

    threading.Thread(target=_delayed_exit, daemon=True).start()
    return "🛑 已卸载全部显存并下发远端关机指令，云端服务将在 2 秒内自动停止释放算力。"


# ==============================================================================
# 1. AI 生图引擎（适配免费 T4 15GB 显存 + 12.7GB 内存）
# ==============================================================================
IMAGE_MODELS = {
    "FLUX.2 Klein 4B (Apache-2.0 · 中英文极速旗舰 · 4步)": {
        "key": "img_flux2_klein",
        "repo": "black-forest-labs/FLUX.2-klein-4B",
        "steps": 4,
        "cfg": 1.0,
        "desc": "Black Forest Labs 新一代开源 Apache-2.0 极速旗舰（免鉴权），原生理解中英文，仅需 4 步即可出商业级光影质感（约 6~10 秒/张）。",
    },
    "Qwen-Image 2.1 Turbo (7B DiT · 中文海报/排版王者 · 8步)": {
        "key": "img_qwen_image_21",
        "repo": "Qwen/Qwen-Image-2.1-Turbo",
        "steps": 8,
        "cfg": 1.0,
        "desc": "通义 7B DiT + Qwen3-VL-8B 极速版（免鉴权），8 步直出高精度中英文排版与国风海报（约 30GB 权重，推荐 48G/192G 节点）。",
    },
    "SANA-Sprint 1.6B (Apache-2.0 · 2步4秒超快草图)": {
        "key": "img_sana_sprint",
        "repo": "Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers",
        "steps": 2,
        "cfg": 4.5,
        "desc": "NVIDIA 1.6B 线性 DiT 极速架构（Apache-2.0 免鉴权），2 步约 4 秒生成 1024px 高清图，适合快速抽卡与构图探索。",
    },
    "RealVisXL V5.0 Lightning (写实摄影极速 · 6步 · T4推荐)": {
        "key": "img_realvisxl",
        "repo": "SG161222/RealVisXL_V5.0_Lightning",
        "steps": 6,
        "cfg": 1.8,
        "desc": "经典 SDXL 写实人像/产品/摄影模型，原生 FP16 跑满 T4 硬件加速，6 步极速出图（约 5~10 秒/张），英文提示词效果最佳。",
    },
    "Animagine XL 4.0 (二次元/日漫插画 · 25步)": {
        "key": "img_animagine4",
        "repo": "cagliostrolab/animagine-xl-4.0",
        "steps": 25,
        "cfg": 5.5,
        "desc": "开源二次元动漫旗舰模型，原生 FP16 稳跑 T4，适合高质量动漫角色、海报与插画（推荐英文标签风格提示词）。",
    },
    "Z-Image-Turbo (4-bit · 中英文/海报极强 · 9步 · 较慢)": {
        "key": "img_z_image_turbo",
        "repo": "Disty0/Z-Image-Turbo-SDNQ-uint4-svd-r32",
        "steps": 9,
        "cfg": 0.0,
        "desc": "阿里通义 Z-Image-Turbo 4-bit 量化版，原生理解中文并支持文字直出；因 T4 无原生 bfloat16 核心，首次加载与推理较慢（约 1~3 分钟）。",
    },
    "FLUX.1-schnell (4-bit NF4 · 开源旗舰极速 · 4步)": {
        "key": "img_flux_schnell",
        "repo": "black-forest-labs/FLUX.1-schnell",
        "steps": 4,
        "cfg": 0.0,
        "desc": "Black Forest Labs 开源生图旗舰极速版（免鉴权），4-bit NF4 量化适配 T4，仅需 4 步即可输出极高光影质感与准确英文排版。",
    },
    "FLUX.1-dev (4-bit NF4 · 顶级画质 · 24步 · 需HF Token)": {
        "key": "img_flux_dev",
        "repo": "black-forest-labs/FLUX.1-dev",
        "steps": 24,
        "cfg": 3.5,
        "desc": "FLUX 顶级精雕版（4-bit NF4）。注意：HuggingFace 官方仓库需申请协议并配置 HF_TOKEN；若无 Token 请直接使用免鉴权的 FLUX.1-schnell。",
    },
    "Juggernaut X v10 (电影级写实大片 · 28步)": {
        "key": "img_juggernaut_x",
        "repo": "RunDiffusion/Juggernaut-X-v10",
        "steps": 28,
        "cfg": 5.0,
        "desc": "RunDiffusion 电影感写实大模型，原生 FP16 常驻 T4 显存跑满速度，擅长细腻皮肤纹理、胶片光影与建筑空间。",
    },
    "Kolors 可图 (FP16 · 原生中文/国潮写实 · 25步)": {
        "key": "img_kolors",
        "repo": "Kwai-Kolors/Kolors-diffusers",
        "steps": 25,
        "cfg": 5.0,
        "desc": "快手开源可图大模型（原生 FP16 + 显存卸载），原生深度理解中文长提示词与古风国潮审美，T4 硬件加速顺畅。",
    },
}

IMAGE_RATIOS = {
    "1:1 方形 (1024 × 1024)": (1024, 1024),
    "16:9 横屏 (1024 × 576)": (1024, 576),
    "9:16 竖屏壁纸/短视频 (576 × 1024)": (576, 1024),
    "3:4 竖版海报 (768 × 1024)": (768, 1024),
    "4:3 横版配图 (1024 × 768)": (1024, 768),
    "快速预览 (768 × 768)": (768, 768),
}

IMAGE_PRESETS = [
    [
        "FLUX.2 Klein 4B (Apache-2.0 · 中英文极速旗舰 · 4步)",
        "极简京都秋日旅行海报，清晨薄雾中的朱红鸟居与石板路，落叶飘散在暖金色晨光里，商业摄影级光影与细腻材质，顶部居中留白",
        "",
        "3:4 竖版海报 (768 × 1024)",
    ],
    [
        "Qwen-Image 2.1 Turbo (7B DiT · 中文海报/排版王者 · 8步)",
        "新中式植物志展陈海报，深绿釉色陶瓷花瓶插着几枝带露水的白色玉兰花，柔和自然侧光，顶部精致宋体大字「春山玉兰」，底部小字「2026 东方美学特展」，构图高级克制",
        "",
        "3:4 竖版海报 (768 × 1024)",
    ],
    [
        "Z-Image-Turbo (4-bit · 中英文/海报极强 · 9步 · 较慢)",
        "电影级写实摄影，一位身穿红色刺绣汉服的中国年轻女子站在西安大雁塔夜景前，手持折扇，灯笼暖光映照面部，浅景深虚化背景，海报顶部有精致金色书法字「长安夜」，超高清细节",
        "",
        "3:4 竖版海报 (768 × 1024)",
    ],
    [
        "RealVisXL V5.0 Lightning (写实摄影极速 · 6步 · T4推荐)",
        "Cinematic editorial portrait photography of a young woman in a cozy rainy Tokyo cafe at night, warm tungsten bokeh lights through rain-streaked glass window, 85mm lens, f/1.4, natural skin texture, film grain, ultra detailed",
        "low quality, blurry, deformed, cartoon, oversaturated, watermark",
        "9:16 竖屏壁纸/短视频 (576 × 1024)",
    ],
    [
        "Animagine XL 4.0 (二次元/日漫插画 · 25步)",
        "masterpiece, best quality, newest, 1girl, silver hair, blue eyes, futuristic cyberpunk jacket, standing on a neon rooftop overlooking a rainy city at night, glowing holograms, dramatic cinematic lighting, makoto shinkai sky",
        "lowres, bad anatomy, bad hands, text, error, missing fingers, worst quality, low quality, blurry",
        "16:9 横屏 (1024 × 576)",
    ],
    [
        "FLUX.1-schnell (4-bit NF4 · 开源旗舰极速 · 4步)",
        "Cinematic macro photography of a crystal glass mechanical watch resting on dark volcanic moss, dramatic studio rim light, razor sharp focus, 8k editorial commercial shoot",
        "",
        "1:1 方形 (1024 × 1024)",
    ],
    [
        "Kolors 可图 (FP16 · 原生中文/国潮写实 · 25步)",
        "国潮电影级写实人像，江南水乡清晨薄雾中的古风少女撑油纸伞走过青石板桥，柔美晨光穿透柳枝，皮肤质感真实细腻，85mm大光圈浅景深",
        "模糊，低画质，畸形手指，水印",
        "3:4 竖版海报 (768 × 1024)",
    ],
]


def _exc_report(e: BaseException) -> str:
    """把异常渲染成可读的完整报告：异常类型 + repr + 完整 traceback。

    旧实现只返回 f"❌ 生图失败：{e}"，当异常的 str(e) 为空串时，
    日志里只剩一个冒号，真实原因完全丢失（22:09 那次就是这样查不出原因）。
    """
    tb = traceback.format_exc()
    if len(tb) > 3000:
        tb = "...(traceback 过长，已截断尾部)...\n" + tb[-3000:]
    return f"{type(e).__name__}: {e!r}\n{tb}"


def _is_corrupt_safetensors_err(e: BaseException) -> bool:
    """区分损坏的 safetensors 缓存与仓库本身缺少 safetensors 权重。"""
    msg = str(e).lower()
    if "could not find" in msg or "no such file" in msg:
        return False
    return (
        ("header too large" in msg)
        or ("deserializing header" in msg)
        or ("safetensorserror" in type(e).__name__.lower())
    )


def _load_image_pipeline(model_label: str):
    try:
        return _load_image_pipeline_inner(model_label, force_download=False)
    except Exception as e:
        if _is_corrupt_safetensors_err(e):
            _purge_hf_repo_cache(IMAGE_MODELS[model_label]["repo"])
            return _load_image_pipeline_inner(model_label, force_download=True)
        raise


def _load_image_pipeline_inner(model_label: str, force_download: bool = False):
    cfg = IMAGE_MODELS[model_label]
    key = cfg["key"]
    repo = cfg["repo"]

    if key == "img_flux2_klein":
        import diffusers

        factory = getattr(diffusers, "Flux2KleinPipeline", None) or getattr(diffusers, "AutoPipelineForText2Image", None)
        if factory is None or (not hasattr(diffusers, "Flux2KleinPipeline")):
            raise RuntimeError(
                f"❌ 当前 diffusers 版本 ({getattr(diffusers, '__version__', '?')}) 尚未包含 Flux2KleinPipeline，"
                "请升级云端依赖：pip install -U 'diffusers>=0.41.0' transformers accelerate"
            )
        dtype = torch.bfloat16 if _use_full_bf16() else torch.float16
        load_kwargs: Dict[str, Any] = {
            "torch_dtype": dtype,
            "low_cpu_mem_usage": True,
            "force_download": force_download,
        }
        used_dev_map = False
        if (not _is_high_vram()) and torch.cuda.device_count() >= 2:
            load_kwargs["device_map"] = "balanced"
            used_dev_map = True
        _log_line(f"🚀 加载 FLUX.2 Klein 4B ({repo}, dtype={dtype}, device_map={load_kwargs.get('device_map')})")
        try:
            pipe = factory.from_pretrained(repo, **load_kwargs)
        except (NotImplementedError, ValueError, RuntimeError) as _dm_err:
            if not used_dev_map:
                raise
            _log_line(f"⚠️ FLUX.2 Klein device_map=balanced 回退为 CPU offload: {_dm_err}")
            load_kwargs.pop("device_map", None)
            used_dev_map = False
            pipe = factory.from_pretrained(repo, **load_kwargs)
        if not used_dev_map:
            if _is_high_vram():
                try:
                    pipe.to("cuda")
                except torch.cuda.OutOfMemoryError:
                    gc.collect()
                    torch.cuda.empty_cache()
                    pipe.enable_model_cpu_offload()
            else:
                if hasattr(pipe, "vae") and pipe.vae is not None and hasattr(pipe.vae, "enable_tiling"):
                    pipe.vae.enable_tiling()
                pipe.enable_model_cpu_offload()
        return pipe

    if key == "img_qwen_image_21":
        import diffusers

        factory = getattr(diffusers, "QwenImage21Pipeline", None)
        if factory is None:
            raise RuntimeError(
                f"❌ 当前 diffusers 版本 ({getattr(diffusers, '__version__', '?')}) 尚未包含 QwenImage21Pipeline，"
                "请升级云端依赖：pip install -U 'diffusers>=0.41.0' transformers accelerate"
            )
        _log_line(f"🚀 加载 Qwen-Image 2.1 Turbo ({repo}, BF16)")
        pipe = factory.from_pretrained(
            repo,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            force_download=force_download,
        )
        if _gpu_total_vram_gb() >= 44:
            try:
                pipe.to("cuda")
            except torch.cuda.OutOfMemoryError:
                _log_line("⚠️ Qwen-Image 2.1 常驻显存不足，自动切换 model_cpu_offload")
                gc.collect()
                torch.cuda.empty_cache()
                if hasattr(pipe, "vae") and pipe.vae is not None and hasattr(pipe.vae, "enable_tiling"):
                    pipe.vae.enable_tiling()
                pipe.enable_model_cpu_offload()
        else:
            if hasattr(pipe, "vae") and pipe.vae is not None and hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()
            pipe.enable_model_cpu_offload()
        return pipe

    if key == "img_sana_sprint":
        import diffusers

        factory = getattr(diffusers, "SanaSprintPipeline", None) or getattr(diffusers, "AutoPipelineForText2Image", None)
        if factory is None:
            raise RuntimeError("当前 diffusers 缺少 SanaSprintPipeline，请升级 diffusers>=0.41.0")
        _log_line(f"🚀 加载 SANA-Sprint 1.6B ({repo}, BF16)")
        pipe = factory.from_pretrained(
            repo,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            force_download=force_download,
        )
        # Turing (sm_75, T4) 缺少 AutoencoderDC 所需 bf16 conv2d 引擎：仅把 VAE 升为 fp32 绕开 cuDNN 报错
        if _is_turing_or_older() and getattr(pipe, "vae", None) is not None:
            pipe.vae.to(dtype=torch.float32)
            _orig_dec = pipe.vae.decode

            @functools.wraps(_orig_dec)
            def _decode_fp32(z, *a, **kw):
                if hasattr(z, "dtype") and z.dtype != torch.float32:
                    z = z.to(dtype=torch.float32)
                return _orig_dec(z, *a, **kw)

            pipe.vae.decode = _decode_fp32
        if _is_high_vram():
            pipe.to("cuda")
        else:
            pipe.enable_model_cpu_offload()
        return pipe

    if key == "img_z_image_turbo":
        from diffusers import ZImagePipeline

        if _use_full_bf16():
            # AMD ROCm 或 >=48GB 大显存：直接加载官方满血 BF16 原版，跳过 SDNQ 量化
            full_repo = "Tongyi-MAI/Z-Image-Turbo"
            _log_line(f"🚀 大显存/ROCm 模式：加载满血原版 {full_repo} (BF16)")
            pipe = ZImagePipeline.from_pretrained(
                full_repo, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, force_download=force_download
            )
            try:
                pipe.to("cuda")
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                if hasattr(pipe, "vae") and pipe.vae is not None and hasattr(pipe.vae, "enable_tiling"):
                    pipe.vae.enable_tiling()
                pipe.enable_model_cpu_offload()
            return pipe

        from sdnq import SDNQConfig  # noqa: F401 - register SDNQ into diffusers/transformers

        # Z-Image-Turbo 在 float16 下极易溢出导致全黑图，必须使用 bfloat16（PyTorch 在 T4 上支持软件 bf16）
        pipe = ZImagePipeline.from_pretrained(
            repo, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, force_download=force_download
        )
        if hasattr(pipe, "vae") and pipe.vae is not None:
            pipe.vae.to(dtype=torch.float32)
            if hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()
        pipe.enable_model_cpu_offload()
        return pipe

    if key in ("img_flux_schnell", "img_flux_dev"):
        from diffusers import FluxPipeline

        if _use_full_bf16():
            # AMD ROCm / 192G 显存：跳过 bitsandbytes（ROCm 易不兼容），直载满血原版 BF16 常驻显存
            _log_line(f"🚀 大显存/ROCm 模式：加载满血原版 {repo} (BF16)")
            try:
                pipe = FluxPipeline.from_pretrained(
                    repo,
                    torch_dtype=torch.bfloat16,
                    low_cpu_mem_usage=True,
                    force_download=force_download,
                )
            except Exception as e:
                err_l = str(e).lower()
                if key == "img_flux_dev" and any(x in err_l for x in ("401", "403", "gated", "restricted", "token")):
                    raise RuntimeError(
                        "❌ FLUX.1-dev 为 HuggingFace 授权门控模型，请先在云端设置已授权的 HF_TOKEN，"
                        "或直接切换使用免鉴权的「FLUX.1-schnell」！"
                    ) from e
                raise
            if _is_high_vram():
                pipe.to("cuda")
            else:
                # 24GB~32GB AMD ROCm 卡（如 Radeon AI PRO R9700 32GB + 55GB 内存）：满血 BF16 配合 CPU offload 防峰值 OOM
                _log_line(f"ℹ️ ROCm 显存 {_gpu_total_vram_gb():.1f}GB < 48GB，满血 BF16 自动启用 model_cpu_offload 防爆显存")
                if hasattr(pipe, "vae") and pipe.vae is not None and hasattr(pipe.vae, "enable_tiling"):
                    pipe.vae.enable_tiling()
                pipe.enable_model_cpu_offload()
            return pipe

        from diffusers import FluxTransformer2DModel, BitsAndBytesConfig as DiffusersBnBConfig
        from transformers import T5EncoderModel, BitsAndBytesConfig as TransformersBnBConfig

        compute_dtype = torch.float16 if _is_turing_or_older() else torch.bfloat16
        df_bnb = DiffusersBnBConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
        )
        tf_bnb = TransformersBnBConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
        )
        try:
            transformer = FluxTransformer2DModel.from_pretrained(
                repo,
                subfolder="transformer",
                quantization_config=df_bnb,
                torch_dtype=compute_dtype,
                low_cpu_mem_usage=True,
                force_download=force_download,
            )
            text_encoder_2 = T5EncoderModel.from_pretrained(
                repo,
                subfolder="text_encoder_2",
                quantization_config=tf_bnb,
                torch_dtype=compute_dtype,
                low_cpu_mem_usage=True,
                force_download=force_download,
            )
            pipe = FluxPipeline.from_pretrained(
                repo,
                transformer=transformer,
                text_encoder_2=text_encoder_2,
                torch_dtype=compute_dtype,
                low_cpu_mem_usage=True,
                force_download=force_download,
            )
        except Exception as e:
            err_l = str(e).lower()
            if key == "img_flux_dev" and any(x in err_l for x in ("401", "403", "gated", "restricted", "token")):
                raise RuntimeError(
                    "❌ FLUX.1-dev 为 HuggingFace 授权门控模型，请先在云端设置已授权的 HF_TOKEN，"
                    "或直接切换使用免鉴权的「FLUX.1-schnell (4-bit NF4 · 开源旗舰极速 · 4步)」！"
                ) from e
            raise
        if hasattr(pipe, "vae") and pipe.vae is not None and hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()
        pipe.enable_model_cpu_offload()
        return pipe

    if key == "img_kolors":
        from diffusers import KolorsPipeline

        pipe = KolorsPipeline.from_pretrained(
            repo,
            torch_dtype=torch.float16,
            variant="fp16",
            low_cpu_mem_usage=True,
            force_download=force_download,
        )
        if _is_high_vram():
            pipe.to("cuda")
        else:
            if hasattr(pipe, "enable_vae_tiling"):
                pipe.enable_vae_tiling()
            pipe.enable_model_cpu_offload()
        return pipe

    from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler

    def _build(use_variant: bool, offload: bool = False):
        use_st = False if "Juggernaut" in repo else None
        pipe = StableDiffusionXLPipeline.from_pretrained(
            repo,
            torch_dtype=torch.float16,
            variant="fp16" if (use_variant and "RealVisXL" in repo) else None,
            use_safetensors=use_st,
            low_cpu_mem_usage=True,
            force_download=force_download,
        )
        if key == "img_realvisxl":
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                pipe.scheduler.config, use_karras_sigmas=True, timestep_spacing="trailing"
            )
        elif key == "img_juggernaut_x":
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                pipe.scheduler.config, use_karras_sigmas=True
            )
        # VAE 精度必须和 UNet 一致：UNet 走 fp16 时若把 VAE upcast 成 fp32，
        # vae.decode 会收到 fp16 latents，直接抛
        # "Input type (c10::Half) and bias type (float) should be the same"。
        try:
            unet_dtype = pipe.unet.dtype
        except Exception:
            unet_dtype = torch.float16
        if hasattr(pipe, "vae") and pipe.vae is not None:
            try:
                pipe.vae.to(dtype=unet_dtype)
            except Exception:
                pass
            if hasattr(pipe, "enable_tiling"):
                try:
                    pipe.enable_tiling()
                except Exception:
                    pass
        if offload:
            pipe.enable_model_cpu_offload()
        else:
            # T4 有 15GB 显存而免费系统内存只有 12.7GB，SDXL FP16 直接常驻 CUDA 可大幅降低内存 OOM 风险
            pipe.to("cuda")
        if hasattr(pipe, "enable_vae_tiling"):
            pipe.enable_vae_tiling()
        if (not _is_high_vram()) and (not IS_ROCM) and hasattr(pipe, "enable_attention_slicing"):
            # T4 是 sm_75，跑不了 xformers/SDPA 高效路径，必须切分注意力省显存；大显存/ROCm 保留原生 SDPA 跑满速
            try:
                pipe.enable_attention_slicing("auto")
            except Exception:
                pass
        return pipe

    try:
        return _build(use_variant=True, offload=False)
    except torch.cuda.OutOfMemoryError:
        _log_line(f"⚠️ {repo} 直接常驻 CUDA 显存不足，清空缓存并改用 CPU offload")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return _build(use_variant=True, offload=True)
    except Exception as e:
        if _is_corrupt_safetensors_err(e):
            raise
        _log_line(f"⚠️ 加载 {repo} (fp16 variant) 失败，降级重试: {type(e).__name__}: {e}")
        try:
            return _build(use_variant=False, offload=False)
        except torch.cuda.OutOfMemoryError:
            _log_line(f"⚠️ {repo} (无 variant) 常驻 CUDA 显存不足，改用 CPU offload")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return _build(use_variant=False, offload=True)


def on_image_model_change(model_label: str):
    cfg = IMAGE_MODELS[model_label]
    return cfg["steps"], cfg["cfg"], f"💡 **{model_label}**：{cfg['desc']}"


@_track_task_fn
def generate_image(
    model_label: str,
    prompt: str,
    neg_prompt: str,
    ratio_label: str,
    steps: int,
    cfg_scale: float,
    seed: int,
    randomize_seed: bool,
    progress=gr.Progress(track_tqdm=True),
):
    if not prompt or not prompt.strip():
        return None, "⚠️ 请先输入画面提示词。", seed, get_system_status_md()

    if not torch.cuda.is_available():
        return None, "❌ 未检测到 GPU！请在 Colab 顶部菜单选择「代码执行程序 → 更改运行时类型 → T4 GPU」。", seed, get_system_status_md()

    t0 = time.time()
    use_seed = int(time.time() * 1000) % (2**31 - 1) if randomize_seed else int(seed)
    width, height = IMAGE_RATIOS.get(ratio_label, (1024, 1024))
    model_cfg = IMAGE_MODELS[model_label]
    total_steps = max(1, int(steps))
    task_id = int(time.time() * 1000) % 10_000_000
    _set_progress(
        active=True,
        task_id=task_id,
        phase="loading",
        model=model_label,
        step=0,
        total_steps=total_steps,
        percent=5,
        download_mb=0.0,
        detail=f"正在准备 {model_label}（首次使用将自动下载模型权重）",
        started_at=t0,
    )

    def _run(pipe):
        mkey = model_cfg["key"]
        is_flux1 = mkey in ("img_flux_schnell", "img_flux_dev")
        is_modern_dit = mkey in ("img_flux2_klein", "img_qwen_image_21", "img_sana_sprint", "img_z_image_turbo")
        gen_device = "cpu" if (is_flux1 or is_modern_dit) else "cuda"
        generator = torch.Generator(device=gen_device).manual_seed(use_seed)

        try:
            call_params = set(inspect.signature(pipe.__call__).parameters.keys())
        except Exception:
            call_params = set()

        kwargs: Dict[str, Any] = dict(
            prompt=prompt.strip(),
            width=width,
            height=height,
            num_inference_steps=total_steps,
            generator=generator,
        )
        if mkey == "img_qwen_image_21" and "true_cfg_scale" in call_params:
            kwargs["true_cfg_scale"] = float(cfg_scale)
            if float(cfg_scale) > 1.0 and neg_prompt and neg_prompt.strip() and "negative_prompt" in call_params:
                kwargs["negative_prompt"] = neg_prompt.strip()
        else:
            if (not call_params) or ("guidance_scale" in call_params):
                kwargs["guidance_scale"] = float(cfg_scale)
            if is_flux1 and ((not call_params) or ("max_sequence_length" in call_params)):
                kwargs["max_sequence_length"] = 256 if mkey == "img_flux_schnell" else 512
            elif (
                mkey not in ("img_z_image_turbo", "img_flux2_klein", "img_sana_sprint", "img_qwen_image_21")
                and neg_prompt
                and neg_prompt.strip()
                and ((not call_params) or ("negative_prompt" in call_params))
            ):
                kwargs["negative_prompt"] = neg_prompt.strip()

        if "callback_on_step_end" in call_params:
            def _step_cb(_pipe, step_idx, _timestep, cb_kwargs):
                cur_step = min(total_steps, int(step_idx) + 1)
                pct = 35 + int((cur_step / total_steps) * 60)
                _set_progress(
                    phase="sampling",
                    step=cur_step,
                    total_steps=total_steps,
                    percent=pct,
                    detail=f"GPU 采样中：第 {cur_step}/{total_steps} 步 ({pct}%)",
                )
                return cb_kwargs

            kwargs["callback_on_step_end"] = _step_cb

        with torch.inference_mode():
            return pipe(**kwargs).images[0]

    try:
        progress(0.1, desc=f"正在加载 {model_label}（首次需下载权重）...")
        with _watch_download_progress(model_label):
            pipe = MODEL_MANAGER.get_or_load(model_cfg["key"], lambda: _load_image_pipeline(model_label), slot="visual")

        _set_progress(
            phase="sampling",
            step=0,
            total_steps=total_steps,
            percent=35,
            detail=f"权重已就绪，开始 GPU 采样（0/{total_steps} 步）...",
        )
        progress(0.35, desc="正在云端 GPU 上采样生成图像...")
        try:
            image = _run(pipe)
        except torch.cuda.OutOfMemoryError:
            # T4 只有 15GB 显存：先清缓存 + 切分注意力重试一次，再退到低分辨率重试。
            _log_line("⚠️ CUDA OOM：清空显存并启用注意力切分后重试")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if hasattr(pipe, "enable_attention_slicing"):
                try:
                    pipe.enable_attention_slicing("max")
                except Exception:
                    pass
            try:
                image = _run(pipe)
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                ow, oh = width, height
                width, height = max(256, width // 2), max(256, height // 2)
                _log_line(f"⚠️ 仍然 OOM：降分辨率重试 {ow}x{oh} -> {width}x{height}")
                image = _run(pipe)

        _set_progress(phase="saving", percent=97, detail="正在保存高清成品图片...")
        out_path = os.path.join(IMG_DIR, _timestamp_name(model_cfg["key"], "png"))
        image.save(out_path)
        elapsed = time.time() - t0
        _set_progress(
            active=False,
            phase="done",
            step=total_steps,
            total_steps=total_steps,
            percent=100,
            detail=f"生图完成（耗时 {elapsed:.1f}s，{width}×{height}）",
        )
        return (
            out_path,
            f"✅ 生图完成！耗时 {elapsed:.1f} 秒｜分辨率 {width}×{height}｜Seed: {use_seed}\n保存路径：{out_path}",
            use_seed,
            get_system_status_md(),
        )
    except Exception as e:
        report = _exc_report(e)
        traceback.print_exc()
        _log_line("=== generate_image FAILED ===\n" + report)
        _set_progress(
            active=False,
            phase="error",
            detail=f"生图失败：{type(e).__name__}: {str(e)[:120]}",
        )
        return None, f"❌ 生图失败：\n{report}", use_seed, get_system_status_md()


# ==============================================================================
# 2. AI 视频引擎（Wan2.1-1.3B & LTX-Video 2B · 4-bit 文本编码器防免费 12.7GB 内存 OOM）
# ==============================================================================
VIDEO_MODELS = {
    "Wan2.1-T2V-1.3B (阿里万相 · 中/英文文生视频)": {
        "key": "vid_wan21_1_3b",
        "repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "mode": "t2v",
        "fps": 16,
        "steps": 28,
        "cfg": 5.0,
        "desc": "阿里万相开源 1.3B 文生视频模型，原生支持中文与英文提示词，T4 下自动启用 4-bit 文本编码器 + 显存分块卸载防崩溃。生成 49 帧(约3秒) 需约 2~4 分钟。",
    },
    "LTX-Video 2B (文生视频 · 快速出片)": {
        "key": "vid_ltx_t2v",
        "repo": "Lightricks/LTX-Video",
        "mode": "t2v",
        "fps": 24,
        "steps": 28,
        "cfg": 3.0,
        "desc": "Lightricks 2B 极速 DiT 视频模型（推荐英文提示词），T4 上速度比 Wan 更快，适合快速测试分镜与动态效果。",
    },
    "LTX-Video 2B (首帧图生视频 · I2V)": {
        "key": "vid_ltx_i2v",
        "repo": "Lightricks/LTX-Video",
        "mode": "i2v",
        "fps": 24,
        "steps": 28,
        "cfg": 3.0,
        "desc": "上传一张图片（可直接把上方生成的图片发过来），让画面按你的运镜提示词动起来！",
    },
}

VIDEO_RESOLUTIONS = {
    "640 × 384 (16:9 省显存快速 · T4 推荐)": (640, 384),
    "832 × 480 (16:9 480P 标准高清)": (832, 480),
    "384 × 640 (9:16 竖屏短视频 · T4 推荐)": (384, 640),
    "480 × 832 (9:16 480P 竖屏高清)": (480, 832),
    "512 × 512 (1:1 方形)": (512, 512),
}

VIDEO_PRESETS = [
    [
        "Wan2.1-T2V-1.3B (阿里万相 · 中/英文文生视频)",
        "一只可爱的橘猫戴着小太阳镜坐在海边沙滩椅上，海浪轻轻拍打沙滩，夕阳金光洒满海面，镜头缓慢推近，电影级质感，自然动态",
        "模糊，抖动，变形，低画质，水印，静止不动",
        "640 × 384 (16:9 省显存快速 · T4 推荐)",
        33,
    ],
    [
        "LTX-Video 2B (文生视频 · 快速出片)",
        "A cinematic drone tracking shot gliding over a glowing cyberpunk neon street in the rain at night, reflections shimmering on wet asphalt, steam rising from vents, smooth 24fps camera motion, photorealistic",
        "worst quality, inconsistent motion, blurry, jittery, distorted, watermark",
        "640 × 384 (16:9 省显存快速 · T4 推荐)",
        49,
    ],
]


def _align_frames(num_frames: int, model_key: str) -> int:
    n = max(17, int(num_frames))
    if model_key == "vid_wan21_1_3b":
        # Wan2.1 帧数要求 4*k + 1
        k = max(4, round((n - 1) / 4))
        return 4 * k + 1
    # LTX-Video 帧数要求 8*k + 1
    k = max(2, round((n - 1) / 8))
    return 8 * k + 1


def _align_dim(val: int, step: int = 32) -> int:
    return max(256, (int(val) // step) * step)


def _purge_hf_repo_cache(repo_id: str) -> None:
    """清理损坏的 HuggingFace 模型缓存目录（如 header too large）以便自动重新下载。"""
    hf_home = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    hub_dir = os.path.join(hf_home, "hub")
    repo_folder = os.path.join(hub_dir, "models--" + repo_id.replace("/", "--"))
    if os.path.isdir(repo_folder):
        print(f"🧹 检测到缓存损坏，正在清理并准备重新下载：{repo_folder}")
        shutil.rmtree(repo_folder, ignore_errors=True)


def _load_video_pipeline(model_label: str):
    try:
        return _load_video_pipeline_inner(model_label, force_download=False)
    except Exception as e:
        if _is_corrupt_safetensors_err(e):
            _purge_hf_repo_cache(VIDEO_MODELS[model_label]["repo"])
            return _load_video_pipeline_inner(model_label, force_download=True)
        raise


def _load_video_pipeline_inner(model_label: str, force_download: bool = False):
    cfg = VIDEO_MODELS[model_label]
    key = cfg["key"]
    repo = cfg["repo"]

    if _use_full_bf16():
        _log_line(f"🚀 大显存/ROCm 模式：视频模型 {repo} 加载满血 BF16 (显存 {_gpu_total_vram_gb():.1f}GB)")
        if key == "vid_wan21_1_3b":
            from diffusers import AutoencoderKLWan, WanPipeline

            vae = AutoencoderKLWan.from_pretrained(
                repo, subfolder="vae", torch_dtype=torch.float32, low_cpu_mem_usage=True, force_download=force_download
            )
            pipe = WanPipeline.from_pretrained(
                repo, vae=vae, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, force_download=force_download
            )
            if _is_high_vram():
                pipe.to("cuda")
            else:
                if hasattr(pipe.vae, "enable_tiling"):
                    pipe.vae.enable_tiling()
                pipe.enable_model_cpu_offload()
            return pipe

        from diffusers import LTXPipeline, LTXImageToVideoPipeline

        pipe_cls = LTXImageToVideoPipeline if key == "vid_ltx_i2v" else LTXPipeline
        pipe = pipe_cls.from_pretrained(
            repo, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, force_download=force_download
        )
        if _is_high_vram():
            pipe.to("cuda")
        else:
            if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()
            pipe.enable_model_cpu_offload()
        return pipe

    from transformers import BitsAndBytesConfig

    bnb_4bit = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    if key == "vid_wan21_1_3b":
        from transformers import UMT5EncoderModel
        from diffusers import AutoencoderKLWan, WanPipeline

        # 关键防爆优化：umT5-XXL 4-bit 量化（从 ~10GB 降至 ~3GB，避免 12.7GB 系统内存崩溃）
        text_encoder = UMT5EncoderModel.from_pretrained(
            repo,
            subfolder="text_encoder",
            quantization_config=bnb_4bit,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            force_download=force_download,
        )
        vae = AutoencoderKLWan.from_pretrained(
            repo, subfolder="vae", torch_dtype=torch.float32, low_cpu_mem_usage=True, force_download=force_download
        )
        pipe = WanPipeline.from_pretrained(
            repo,
            text_encoder=text_encoder,
            vae=vae,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            force_download=force_download,
        )
        if hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()
        pipe.enable_model_cpu_offload()
        return pipe

    from transformers import T5EncoderModel
    from diffusers import LTXPipeline, LTXImageToVideoPipeline

    text_encoder = T5EncoderModel.from_pretrained(
        repo,
        subfolder="text_encoder",
        quantization_config=bnb_4bit,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        force_download=force_download,
    )
    pipe_cls = LTXImageToVideoPipeline if key == "vid_ltx_i2v" else LTXPipeline
    pipe = pipe_cls.from_pretrained(
        repo,
        text_encoder=text_encoder,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        force_download=force_download,
    )
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    pipe.enable_model_cpu_offload()
    return pipe


def on_video_model_change(model_label: str):
    cfg = VIDEO_MODELS[model_label]
    is_i2v = cfg["mode"] == "i2v"
    return (
        cfg["steps"],
        cfg["cfg"],
        cfg["fps"],
        gr.update(visible=is_i2v),
        f"💡 **{model_label}**：{cfg['desc']}",
    )


@_track_task_fn
def generate_video(
    model_label: str,
    prompt: str,
    neg_prompt: str,
    init_image: Optional[Image.Image],
    res_label: str,
    num_frames: int,
    steps: int,
    cfg_scale: float,
    fps: int,
    seed: int,
    randomize_seed: bool,
    progress=gr.Progress(track_tqdm=True),
):
    if not prompt or not prompt.strip():
        return None, "⚠️ 请先输入视频画面与运镜提示词。", seed, get_system_status_md()

    if not torch.cuda.is_available():
        return None, "❌ 未检测到 GPU！请在 Colab 顶部菜单选择「代码执行程序 → 更改运行时类型 → T4 GPU」。", seed, get_system_status_md()

    model_cfg = VIDEO_MODELS[model_label]
    if model_cfg["mode"] == "i2v" and init_image is None:
        return None, "⚠️ 当前选择了图生视频 (I2V) 模式，请先上传一张首帧参考图。", seed, get_system_status_md()

    t0 = time.time()
    use_seed = int(time.time() * 1000) % (2**31 - 1) if randomize_seed else int(seed)
    raw_w, raw_h = VIDEO_RESOLUTIONS.get(res_label, (640, 384))
    step_align = 16 if model_cfg["key"] == "vid_wan21_1_3b" else 32
    width, height = _align_dim(raw_w, step_align), _align_dim(raw_h, step_align)
    aligned_frames = _align_frames(num_frames, model_cfg["key"])

    try:
        from diffusers.utils import export_to_video

        progress(0.1, desc=f"正在加载 {model_label}（首次需下载权重）...")
        pipe = MODEL_MANAGER.get_or_load(model_cfg["key"], lambda: _load_video_pipeline(model_label))

        progress(0.3, desc=f"正在 T4 GPU 上生成 {aligned_frames} 帧视频（约 1~4 分钟，请耐心等待）...")
        generator = torch.Generator(device="cpu").manual_seed(use_seed)

        kwargs = dict(
            prompt=prompt.strip(),
            negative_prompt=(neg_prompt or "").strip(),
            width=width,
            height=height,
            num_frames=aligned_frames,
            num_inference_steps=int(steps),
            guidance_scale=float(cfg_scale),
            generator=generator,
        )
        if model_cfg["mode"] == "i2v":
            kwargs["image"] = init_image.convert("RGB").resize((width, height), Image.LANCZOS)

        with torch.inference_mode():
            frames = pipe(**kwargs).frames[0]

        out_path = os.path.join(VID_DIR, _timestamp_name(model_cfg["key"], "mp4"))
        export_to_video(frames, out_path, fps=int(fps))
        elapsed = time.time() - t0
        dur = aligned_frames / max(1, int(fps))
        return (
            out_path,
            f"✅ 视频生成完成！耗时 {elapsed:.1f} 秒｜{width}×{height} · {aligned_frames}帧 ({dur:.1f}秒 @ {fps}fps)｜Seed: {use_seed}\n保存路径：{out_path}",
            use_seed,
            get_system_status_md(),
        )
    except Exception as e:
        traceback.print_exc()
        return None, f"❌ 视频生成失败：{e}\n💡 提示：若提示显存不足，请降低分辨率至 640×384 并将帧数降至 25~33 帧后重试。", use_seed, get_system_status_md()


# ==============================================================================
# 3. AI 语音引擎（F5-TTS 零样本声音克隆 + Edge-TTS 微软零显存主播配音）
# ==============================================================================
EDGE_VOICES = {
    "晓晓 · 温暖自然女声 (中文普通话)": "zh-CN-XiaoxiaoNeural",
    "云希 · 阳光青年男声 (中文普通话)": "zh-CN-YunxiNeural",
    "云扬 · 专业新闻男声 (中文普通话)": "zh-CN-YunyangNeural",
    "晓伊 · 活泼可爱女声 (中文普通话)": "zh-CN-XiaoyiNeural",
    "晓北 · 东北幽默女声 (中文方言)": "zh-CN-liaoning-XiaobeiNeural",
    "晓臻 · 温柔台湾女声 (台湾国语)": "zh-TW-HsiaoChenNeural",
    "晓曼 · 粤语女声 (香港粤语)": "zh-HK-HiuMaanNeural",
    "Aria · 自然美式女声 (English)": "en-US-AriaNeural",
    "Guy · 磁性美式男声 (English)": "en-US-GuyNeural",
    "Nanami · 自然日语女声 (日本語)": "ja-JP-NanamiNeural",
}


@_track_task_fn
def generate_edge_tts(text: str, voice_label: str, rate_pct: int, pitch_hz: int):
    if not text or not text.strip():
        return None, "⚠️ 请先输入要配音的文本内容。", get_system_status_md()

    t0 = time.time()
    voice_id = EDGE_VOICES.get(voice_label, "zh-CN-XiaoxiaoNeural")
    rate_str = f"{rate_pct:+d}%"
    pitch_str = f"{pitch_hz:+d}Hz"
    out_path = os.path.join(AUD_DIR, _timestamp_name("edge_tts", "mp3"))

    async def _run():
        import edge_tts

        comm = edge_tts.Communicate(text.strip(), voice=voice_id, rate=rate_str, pitch=pitch_str)
        await comm.save(out_path)

    try:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            # 在独立线程中运行事件循环避免冲突
            err_holder = []

            def _runner():
                try:
                    asyncio.run(_run())
                except Exception as ex:
                    err_holder.append(ex)

            th = threading.Thread(target=_runner)
            th.start()
            th.join()
            if err_holder:
                raise err_holder[0]
        else:
            asyncio.run(_run())

        elapsed = time.time() - t0
        return (
            out_path,
            f"✅ 微软主播配音完成！（0 显存占用，耗时 {elapsed:.1f} 秒）\n音色：{voice_label}｜保存路径：{out_path}",
            get_system_status_md(),
        )
    except Exception as e:
        traceback.print_exc()
        return None, f"❌ Edge-TTS 配音失败：{e}", get_system_status_md()


def _load_f5tts():
    from f5_tts.api import F5TTS

    return F5TTS(device=_audio_device())


@_track_task_fn
def generate_f5_tts(
    ref_audio_path: Optional[str],
    ref_text: str,
    gen_text: str,
    speed: float,
    remove_silence: bool,
    seed: int,
    randomize_seed: bool,
    progress=gr.Progress(track_tqdm=True),
):
    if not ref_audio_path:
        return None, "⚠️ 请先上传或录制一段 3~10 秒的清晰参考音频！", seed, get_system_status_md()
    if not gen_text or not gen_text.strip():
        return None, "⚠️ 请输入希望克隆音色说出的台词文本。", seed, get_system_status_md()

    t0 = time.time()
    use_seed = int(time.time() * 1000) % (2**31 - 1) if randomize_seed else int(seed)
    out_path = os.path.join(AUD_DIR, _timestamp_name("f5_clone", "wav"))

    try:
        progress(0.2, desc="正在加载 F5-TTS 声音克隆模型...")
        f5 = MODEL_MANAGER.get_or_load("aud_f5_tts", _load_f5tts, slot="audio")

        progress(0.5, desc="正在克隆音色并合成语音...")
        infer_kwargs = dict(
            ref_file=ref_audio_path,
            ref_text=(ref_text or "").strip(),
            gen_text=gen_text.strip(),
            file_wave=out_path,
            speed=float(speed),
            remove_silence=bool(remove_silence),
            seed=use_seed,
        )
        sig = inspect.signature(f5.infer)
        filtered = {k: v for k, v in infer_kwargs.items() if k in sig.parameters}
        f5.infer(**filtered)

        elapsed = time.time() - t0
        return (
            out_path,
            f"✅ 声音克隆合成完成！耗时 {elapsed:.1f} 秒｜Seed: {use_seed}\n保存路径：{out_path}",
            use_seed,
            get_system_status_md(),
        )
    except Exception as e:
        traceback.print_exc()
        return None, f"❌ F5-TTS 克隆失败：{e}", use_seed, get_system_status_md()


def _ensure_gpt_sovits_server() -> subprocess.Popen:
    """按需拉取 GPT-SoVITS（若已挂载 Google Drive 则直接复用云盘缓存），并启动 api_v2.py 本地推理服务。"""
    import urllib.request
    from huggingface_hub import snapshot_download

    if not os.path.isdir(os.path.join(GPT_SOVITS_DIR, "GPT_SoVITS")):
        print(f"📥 正在克隆 GPT-SoVITS 到 {GPT_SOVITS_DIR} ...")
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/RVC-Boss/GPT-SoVITS.git", GPT_SOVITS_DIR],
            check=True,
        )

    pretrained_dir = os.path.join(GPT_SOVITS_DIR, "GPT_SoVITS", "pretrained_models")
    marker = os.path.join(pretrained_dir, ".t4_ready")
    if not os.path.exists(marker):
        print("📥 正在下载 GPT-SoVITS 核心预训练权重（若已挂载云盘，下次免下载）...")
        os.makedirs(pretrained_dir, exist_ok=True)
        snapshot_download(
            repo_id="lj1095/GPT-SoVITS",
            local_dir=pretrained_dir,
            allow_patterns=["*.pth", "*.ckpt", "*.bin", "*.json", "*.txt", "*.yaml", "chinese-*/*", "gsv-v2final-pretrained/*"],
        )
        with open(marker, "w") as f:
            f.write("ok")

    try:
        import LangSegment  # noqa: F401
        import pypinyin  # noqa: F401
    except ImportError:
        print("📦 正在安装 GPT-SoVITS 推理所需依赖...")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "LangSegment",
                "pypinyin",
                "jieba_fast",
                "cn2an",
                "g2p_en",
                "wordsegment",
                "pytorch_lightning",
                "onnxruntime",
                "ffmpeg-python",
                "fastapi",
                "uvicorn",
            ],
            check=False,
        )

    subprocess.run(["pkill", "-f", "api_v2.py"], check=False)
    time.sleep(0.8)
    proc = subprocess.Popen(
        [sys.executable, "api_v2.py", "-a", "127.0.0.1", "-p", "9880", "-c", "GPT_SoVITS/configs/tts_infer.yaml"],
        cwd=GPT_SOVITS_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    deadline = time.time() + 120
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = proc.stdout.read().decode("utf-8", errors="replace")[-800:] if proc.stdout else ""
            raise RuntimeError(f"GPT-SoVITS 服务启动退出: {tail}")
        try:
            with urllib.request.urlopen("http://127.0.0.1:9880/docs", timeout=2) as resp:
                if resp.status == 200:
                    return proc
        except Exception:
            pass
        time.sleep(2.0)
    raise RuntimeError("GPT-SoVITS api_v2.py 启动超时（120秒）")


@_track_task_fn
def generate_gpt_sovits(
    ref_audio_path: Optional[str],
    prompt_text: str,
    prompt_lang: str,
    gen_text: str,
    text_lang: str,
    speed_factor: float,
    progress=gr.Progress(track_tqdm=True),
):
    if not ref_audio_path or not os.path.isfile(ref_audio_path):
        return None, "⚠️ 请先上传 3~10 秒清晰参考音频！", get_system_status_md()
    if not gen_text or not gen_text.strip():
        return None, "⚠️ 请输入要克隆合成的台词文本！", get_system_status_md()

    t0 = time.time()
    out_path = os.path.join(AUD_DIR, _timestamp_name("gpt_sovits", "wav"))
    try:
        import json as _json
        import urllib.request

        progress(0.2, desc="正在准备 GPT-SoVITS 服务（首次需拉取仓库与权重）...")
        MODEL_MANAGER.get_or_load("aud_gpt_sovits", _ensure_gpt_sovits_server, slot="audio")

        progress(0.6, desc="正在使用 GPT-SoVITS 克隆音色并合成...")
        payload = _json.dumps(
            {
                "text": gen_text.strip(),
                "text_lang": text_lang,
                "ref_audio_path": ref_audio_path,
                "prompt_text": (prompt_text or "").strip(),
                "prompt_lang": prompt_lang,
                "speed_factor": float(speed_factor),
                "text_split_method": "cut5",
                "media_type": "wav",
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            "http://127.0.0.1:9880/tts",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            audio_bytes = resp.read()
        with open(out_path, "wb") as f:
            f.write(audio_bytes)

        elapsed = time.time() - t0
        return (
            out_path,
            f"✅ GPT-SoVITS 克隆合成完成！耗时 {elapsed:.1f} 秒\n保存路径：{out_path}",
            get_system_status_md(),
        )
    except Exception as e:
        traceback.print_exc()
        return None, f"❌ GPT-SoVITS 克隆失败：{e}", get_system_status_md()


def _load_indextts2():
    """按需克隆并加载 B 站 IndexTTS-2 零样本克隆引擎（优先常驻 GPU1）。"""
    from huggingface_hub import snapshot_download

    if not os.path.isdir(os.path.join(INDEXTTS_DIR, "indextts")):
        print(f"📥 正在克隆 IndexTTS 到 {INDEXTTS_DIR} ...")
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/index-tts/index-tts.git", INDEXTTS_DIR],
            check=True,
        )

    ckpt_dir = os.path.join(INDEXTTS_DIR, "checkpoints")
    marker = os.path.join(ckpt_dir, ".t4_ready")
    if not os.path.exists(marker):
        print("📥 正在按需下载 IndexTTS-2 权重（首次约需 1~3 分钟）...")
        os.makedirs(ckpt_dir, exist_ok=True)
        snapshot_download(repo_id="IndexTeam/IndexTTS-2", local_dir=ckpt_dir)
        with open(marker, "w", encoding="utf-8") as f:
            f.write("ok")

    if INDEXTTS_DIR not in sys.path:
        sys.path.insert(0, INDEXTTS_DIR)

    try:
        import omegaconf  # noqa: F401
        import einops  # noqa: F401
    except ImportError:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "omegaconf", "einops", "librosa", "soundfile", "modelscope", "cn2an", "jieba", "pypinyin"],
            check=False,
        )

    tts_cls = None
    for mod_name, cls_name in (
        ("indextts.infer_v2", "IndexTTS2"),
        ("indextts.infer_v2_5", "IndexTTS2"),
        ("indextts.infer", "IndexTTS"),
    ):
        try:
            mod = __import__(mod_name, fromlist=[cls_name])
            tts_cls = getattr(mod, cls_name)
            break
        except Exception:
            continue
    if tts_cls is None:
        raise ImportError("无法导入 IndexTTS2 推理类，请检查 index-tts 仓库版本。")

    cfg_path = os.path.join(ckpt_dir, "config.yaml")
    init_kwargs = dict(
        cfg_path=cfg_path,
        model_dir=ckpt_dir,
        use_fp16=True,
        device=_audio_device(),
    )
    sig = inspect.signature(tts_cls.__init__)
    filtered = {k: v for k, v in init_kwargs.items() if k in sig.parameters}
    return tts_cls(**filtered)


@_track_task_fn
def generate_indextts2(
    ref_audio_path: Optional[str],
    gen_text: str,
    emo_text: str = "",
    progress=gr.Progress(track_tqdm=True),
):
    if not ref_audio_path or not os.path.isfile(ref_audio_path):
        return None, "⚠️ 请先上传 3~10 秒清晰参考音频！", get_system_status_md()
    if not gen_text or not gen_text.strip():
        return None, "⚠️ 请输入要合成的台词文本！", get_system_status_md()

    t0 = time.time()
    out_path = os.path.join(AUD_DIR, _timestamp_name("indextts2", "wav"))
    try:
        progress(0.2, desc="正在按需加载 IndexTTS-2（多卡自动放 GPU1）...")
        tts = MODEL_MANAGER.get_or_load("aud_indextts2", _load_indextts2, slot="audio")

        progress(0.6, desc="正在使用 IndexTTS-2 合成高自然度语音...")
        infer_kwargs = dict(
            spk_audio_prompt=ref_audio_path,
            audio_prompt=ref_audio_path,
            text=gen_text.strip(),
            output_path=out_path,
        )
        if emo_text and emo_text.strip():
            infer_kwargs["use_emo_text"] = True
            infer_kwargs["emo_text"] = emo_text.strip()
        sig = inspect.signature(tts.infer)
        filtered = {k: v for k, v in infer_kwargs.items() if k in sig.parameters}
        tts.infer(**filtered)

        elapsed = time.time() - t0
        return (
            out_path,
            f"✅ IndexTTS-2 克隆合成完成！耗时 {elapsed:.1f} 秒\n保存路径：{out_path}",
            get_system_status_md(),
        )
    except Exception as e:
        report = _exc_report(e)
        traceback.print_exc()
        _log_line("=== generate_indextts2 FAILED ===\n" + report)
        return None, f"❌ IndexTTS-2 合成失败：\n{report}", get_system_status_md()


def _load_cosyvoice2():
    """按需克隆并加载阿里通义 CosyVoice 2 (0.5B)（优先常驻 GPU1）。"""
    from huggingface_hub import snapshot_download

    if not os.path.isdir(os.path.join(COSYVOICE_DIR, "cosyvoice")):
        print(f"📥 正在克隆 CosyVoice 到 {COSYVOICE_DIR} ...")
        subprocess.run(
            ["git", "clone", "--recursive", "--depth", "1", "https://github.com/FunAudioLLM/CosyVoice.git", COSYVOICE_DIR],
            check=True,
        )

    model_dir = os.path.join(COSYVOICE_DIR, "pretrained_models", "CosyVoice2-0.5B")
    marker = os.path.join(model_dir, ".t4_ready")
    if not os.path.exists(marker):
        print("📥 正在按需下载 CosyVoice2-0.5B 权重（首次约需 1~3 分钟）...")
        os.makedirs(model_dir, exist_ok=True)
        snapshot_download(repo_id="FunAudioLLM/CosyVoice2-0.5B", local_dir=model_dir)
        with open(marker, "w", encoding="utf-8") as f:
            f.write("ok")

    matcha_dir = os.path.join(COSYVOICE_DIR, "third_party", "Matcha-TTS")
    for p in (matcha_dir, COSYVOICE_DIR):
        if p not in sys.path:
            sys.path.insert(0, p)

    try:
        from cosyvoice.cli.cosyvoice import CosyVoice2  # noqa: F401
    except ImportError:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "hyperpyyaml",
                "conformer",
                "inflect",
                "onnxruntime",
                "WeTextProcessing",
                "modelscope",
                "hydra-core",
                "lightning",
            ],
            check=False,
        )

    cls = None
    try:
        from cosyvoice.cli.cosyvoice import CosyVoice2
        cls = CosyVoice2
    except Exception:
        from cosyvoice.cli.cosyvoice import AutoModel
        cls = AutoModel

    init_kwargs = dict(model_dir=model_dir, fp16=True)
    sig = inspect.signature(cls.__init__)
    filtered = {k: v for k, v in init_kwargs.items() if k in sig.parameters}
    return cls(**filtered)


@_track_task_fn
def generate_cosyvoice2(
    ref_audio_path: Optional[str],
    prompt_text: str,
    gen_text: str,
    instruct_text: str = "",
    speed: float = 1.0,
    progress=gr.Progress(track_tqdm=True),
):
    if not ref_audio_path or not os.path.isfile(ref_audio_path):
        return None, "⚠️ 请先上传 3~10 秒清晰参考音频！", get_system_status_md()
    if not gen_text or not gen_text.strip():
        return None, "⚠️ 请输入要合成的台词文本！", get_system_status_md()

    t0 = time.time()
    out_path = os.path.join(AUD_DIR, _timestamp_name("cosyvoice2", "wav"))
    try:
        import torchaudio
        from cosyvoice.utils.file_utils import load_wav

        progress(0.2, desc="正在按需加载 CosyVoice 2-0.5B（多卡自动放 GPU1）...")
        cv = MODEL_MANAGER.get_or_load("aud_cosyvoice2", _load_cosyvoice2, slot="audio")

        progress(0.6, desc="正在使用 CosyVoice 2 克隆音色与情感韵律...")
        prompt_speech_16k = load_wav(ref_audio_path, 16000)

        chunks = []
        if instruct_text and instruct_text.strip() and hasattr(cv, "inference_instruct2"):
            gen = cv.inference_instruct2(
                gen_text.strip(),
                instruct_text.strip(),
                prompt_speech_16k,
                stream=False,
                speed=float(speed),
            )
        else:
            gen = cv.inference_zero_shot(
                gen_text.strip(),
                (prompt_text or "").strip(),
                prompt_speech_16k,
                stream=False,
                speed=float(speed),
            )
        for item in gen:
            chunks.append(item["tts_speech"])
        if not chunks:
            raise RuntimeError("CosyVoice 2 未返回音频张量")

        full_audio = torch.cat(chunks, dim=1)
        torchaudio.save(out_path, full_audio, getattr(cv, "sample_rate", 24000))
        elapsed = time.time() - t0
        return (
            out_path,
            f"✅ CosyVoice 2 合成完成！耗时 {elapsed:.1f} 秒\n保存路径：{out_path}",
            get_system_status_md(),
        )
    except Exception as e:
        report = _exc_report(e)
        traceback.print_exc()
        _log_line("=== generate_cosyvoice2 FAILED ===\n" + report)
        return None, f"❌ CosyVoice 2 合成失败：\n{report}", get_system_status_md()


# ==============================================================================
# 4. 一键音视频合成（给无声 AI 视频配上人声旁白 / BGM，产出完整有声 MP4）
# ==============================================================================
def _ffmpeg_bin() -> str:
    """优先使用系统 ffmpeg，缺失时回退到 imageio-ffmpeg 内置二进制（兼容无 apt 预装环境）。"""
    sys_ff = shutil.which("ffmpeg")
    if sys_ff:
        return sys_ff
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


@_track_task_fn
def mux_video_audio(
    video_path: Optional[str],
    voice_path: Optional[str],
    bgm_path: Optional[str],
    voice_vol: float,
    bgm_vol: float,
    loop_video_to_audio: bool,
):
    if not video_path or not os.path.isfile(video_path):
        return None, "⚠️ 请先提供或上传一个视频文件（可直接从视频页一键发送）。"
    if not voice_path and not bgm_path:
        return None, "⚠️ 请至少提供一条人声配音或背景音乐 BGM。"

    out_path = os.path.join(MUX_DIR, _timestamp_name("final_av", "mp4"))

    try:
        cmd = [_ffmpeg_bin(), "-y"]
        if loop_video_to_audio:
            cmd += ["-stream_loop", "-1"]
        cmd += ["-i", video_path]

        input_idx = 1
        voice_idx = None
        bgm_idx = None
        if voice_path and os.path.isfile(voice_path):
            cmd += ["-i", voice_path]
            voice_idx = input_idx
            input_idx += 1
        if bgm_path and os.path.isfile(bgm_path):
            cmd += ["-stream_loop", "-1", "-i", bgm_path]
            bgm_idx = input_idx
            input_idx += 1

        if voice_idx is not None and bgm_idx is not None:
            filter_complex = (
                f"[{voice_idx}:a]volume={voice_vol:.2f}[a1];"
                f"[{bgm_idx}:a]volume={bgm_vol:.2f}[a2];"
                f"[a1][a2]amix=inputs=2:duration=first:dropout_transition=2[aout]"
            )
            cmd += ["-filter_complex", filter_complex, "-map", "0:v:0", "-map", "[aout]"]
        elif voice_idx is not None:
            cmd += [
                "-filter_complex",
                f"[{voice_idx}:a]volume={voice_vol:.2f}[aout]",
                "-map",
                "0:v:0",
                "-map",
                "[aout]",
            ]
        else:
            cmd += [
                "-filter_complex",
                f"[{bgm_idx}:a]volume={bgm_vol:.2f}[aout]",
                "-map",
                "0:v:0",
                "-map",
                "[aout]",
            ]

        cmd += [
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            out_path,
        ]

        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            return None, f"❌ FFmpeg 合成失败：\n{res.stderr[-600:]}"

        return out_path, f"✅ 有声视频合成成功！\n保存路径：{out_path}"
    except Exception as e:
        return None, f"❌ 合成异常：{e}"


def list_gallery_files() -> Tuple[List[str], List[str], str]:
    imgs = sorted(glob.glob(os.path.join(IMG_DIR, "*.png")), key=os.path.getmtime, reverse=True)[:24]
    vids = sorted(
        glob.glob(os.path.join(VID_DIR, "*.mp4")) + glob.glob(os.path.join(MUX_DIR, "*.mp4")),
        key=os.path.getmtime,
        reverse=True,
    )[:12]
    auds = sorted(
        glob.glob(os.path.join(AUD_DIR, "*.wav")) + glob.glob(os.path.join(AUD_DIR, "*.mp3")),
        key=os.path.getmtime,
        reverse=True,
    )[:12]
    summary = (
        f"📂 输出根目录：`{OUTPUT_DIR}`\n\n"
        f"- 图片：`{len(imgs)}` 张｜视频/成品：`{len(vids)}` 条｜音频：`{len(auds)}` 条\n"
    )
    if auds:
        summary += "\n**最近生成的音频文件：**\n" + "\n".join(f"- `{os.path.basename(a)}`" for a in auds[:6])
    return imgs, vids, summary


# ==============================================================================
# Gradio 仿 EasyColab 傻瓜式创作工作台界面
# ==============================================================================
CUSTOM_CSS = """
.ec-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #312e81 100%);
    color: #f8fafc;
    padding: 20px 26px;
    border-radius: 14px;
    margin-bottom: 14px;
    border: 1px solid rgba(148, 163, 184, 0.2);
    box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.35);
}
.ec-header h1 {
    margin: 0 0 6px 0;
    font-size: 1.65rem;
    font-weight: 700;
    color: #ffffff;
}
.ec-header p {
    margin: 0;
    font-size: 0.94rem;
    color: #cbd5e1;
}
.ec-status-card {
    background: rgba(15, 23, 42, 0.04);
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 10px;
    padding: 10px 14px;
}
"""

HEADER_HTML = """
<div class="ec-header">
    <h1>⚡ EasyColab-T4 Studio · 免费 T4 多模态 AI 傻瓜创作工作台</h1>
    <p>专为 Google Colab 免费层 <b>T4 GPU (15GB 显存)</b> 深度优化 · 集成 <b>Z-Image-Turbo / RealVisXL / Wan2.1 / LTX-Video / F5-TTS / Edge-TTS</b> · 切换模型自动清显存防崩溃</p>
</div>
"""


def build_ui() -> gr.Blocks:
    blocks_sig = inspect.signature(gr.Blocks.__init__)
    blocks_kwargs: Dict[str, Any] = {"title": "EasyColab-T4 Studio"}
    if "css" in blocks_sig.parameters:
        blocks_kwargs["css"] = CUSTOM_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(HEADER_HTML)

        # 顶部硬件仪表盘 + 一键显存管理栏
        with gr.Row(elem_classes=["ec-status-card"]):
            with gr.Column(scale=8):
                status_md = gr.Markdown(value=get_system_status_md())
            with gr.Column(scale=2, min_width=180):
                refresh_status_btn = gr.Button("🔄 刷新显存状态", size="sm")
                unload_vram_btn = gr.Button("🧹 一键释放显存", size="sm", variant="stop")

        with gr.Tabs() as main_tabs:
            # ==================================================================
            # Tab 1: AI 生图
            # ==================================================================
            with gr.TabItem("🎨 AI 生图 (Z-Image / SDXL)", id="tab_img"):
                with gr.Row():
                    with gr.Column(scale=5):
                        img_model = gr.Dropdown(
                            choices=list(IMAGE_MODELS.keys()),
                            value=list(IMAGE_MODELS.keys())[0],
                            label="选择生图模型（切换时自动释放旧模型显存）",
                        )
                        img_model_desc = gr.Markdown(
                            f"💡 **{list(IMAGE_MODELS.keys())[0]}**：{IMAGE_MODELS[list(IMAGE_MODELS.keys())[0]]['desc']}"
                        )
                        img_prompt = gr.Textbox(
                            label="画面提示词 (Prompt)",
                            placeholder="描述画面主体、构图、光影、风格（Z-Image-Turbo 支持直接写中文和海报文字）...",
                            lines=4,
                        )
                        img_neg = gr.Textbox(
                            label="反向提示词 (Negative Prompt · SDXL 系列有效，可留空)",
                            value="low quality, blurry, deformed, watermark",
                            lines=2,
                        )
                        img_ratio = gr.Dropdown(
                            choices=list(IMAGE_RATIOS.keys()),
                            value="3:4 竖版海报 (768 × 1024)",
                            label="输出比例与分辨率",
                        )
                        with gr.Row():
                            img_steps = gr.Slider(4, 40, value=6, step=1, label="采样步数 (Steps)")
                            img_cfg = gr.Slider(0.0, 10.0, value=1.8, step=0.1, label="引导系数 (CFG)")
                        with gr.Row():
                            img_seed = gr.Number(value=42, precision=0, label="随机种子 (Seed)")
                            img_rand_seed = gr.Checkbox(value=True, label="🎲 每次随机")
                        img_gen_btn = gr.Button("✨ 一键生成图片", variant="primary", size="lg")

                    with gr.Column(scale=5):
                        img_out = gr.Image(label="生成结果（右键或右上角下载）", type="filepath", height=480)
                        img_log = gr.Textbox(label="运行日志", interactive=False, lines=3)
                        send_img_to_i2v_btn = gr.Button("➡️ 发送此图到「AI 视频 · 图生视频 (I2V)」", variant="secondary")

                with gr.Accordion("📚 一键体验提示词模板（点击即填充）", open=True):
                    gr.Examples(
                        examples=IMAGE_PRESETS,
                        inputs=[img_model, img_prompt, img_neg, img_ratio],
                    )

            # ==================================================================
            # Tab 2: AI 视频 (文生视频 & 图生视频)
            # ==================================================================
            with gr.TabItem("🎬 AI 视频 (Wan2.1 / LTX-Video)", id="tab_vid"):
                with gr.Row():
                    with gr.Column(scale=5):
                        vid_model = gr.Dropdown(
                            choices=list(VIDEO_MODELS.keys()),
                            value=list(VIDEO_MODELS.keys())[0],
                            label="选择视频模型（已开启 4-bit 文本编码器防 T4 爆内存）",
                        )
                        vid_model_desc = gr.Markdown(
                            f"💡 **{list(VIDEO_MODELS.keys())[0]}**：{VIDEO_MODELS[list(VIDEO_MODELS.keys())[0]]['desc']}"
                        )
                        vid_init_img = gr.Image(
                            label="📌 首帧参考图（图生视频 I2V 专用）",
                            type="pil",
                            height=220,
                            visible=False,
                        )
                        vid_prompt = gr.Textbox(
                            label="视频画面与运镜描述 (Prompt)",
                            placeholder="描述画面主体动作、镜头运动（如缓慢推近、航拍环绕）、光影氛围...",
                            lines=4,
                        )
                        vid_neg = gr.Textbox(
                            label="反向提示词 (Negative Prompt)",
                            value="worst quality, blurry, jittery, distorted, watermark",
                            lines=2,
                        )
                        vid_res = gr.Dropdown(
                            choices=list(VIDEO_RESOLUTIONS.keys()),
                            value="640 × 384 (16:9 省显存快速 · T4 推荐)",
                            label="视频分辨率（免费 T4 推荐先用 640×384 快速出片）",
                        )
                        with gr.Row():
                            vid_frames = gr.Slider(
                                17, 81, value=33, step=8, label="总帧数（自动对齐模型步长，33~49帧最稳）"
                            )
                            vid_fps = gr.Slider(12, 30, value=16, step=1, label="帧率 (FPS)")
                        with gr.Row():
                            vid_steps = gr.Slider(15, 50, value=28, step=1, label="采样步数")
                            vid_cfg = gr.Slider(1.0, 9.0, value=5.0, step=0.5, label="引导系数 (CFG)")
                        with gr.Row():
                            vid_seed = gr.Number(value=42, precision=0, label="随机种子 (Seed)")
                            vid_rand_seed = gr.Checkbox(value=True, label="🎲 每次随机")
                        vid_gen_btn = gr.Button("🎬 开始生成视频", variant="primary", size="lg")

                    with gr.Column(scale=5):
                        vid_out = gr.Video(label="生成的视频预览", height=420, autoplay=True)
                        vid_log = gr.Textbox(label="运行日志", interactive=False, lines=4)
                        send_vid_to_mux_btn = gr.Button("➡️ 发送此视频到「一键配音合成」", variant="secondary")

                with gr.Accordion("📚 视频一键提示词模板", open=True):
                    gr.Examples(
                        examples=VIDEO_PRESETS,
                        inputs=[vid_model, vid_prompt, vid_neg, vid_res, vid_frames],
                    )

            # ==================================================================
            # Tab 3: AI 语音 (声音克隆 F5-TTS & 零显存主播配音 Edge-TTS)
            # ==================================================================
            with gr.TabItem("🎙️ 语音合成 & 声音克隆", id="tab_aud"):
                with gr.Tabs():
                    with gr.TabItem("🔥 F5-TTS 零样本声音克隆（中/英双语 · 3~10秒参考音）"):
                        with gr.Row():
                            with gr.Column(scale=5):
                                f5_ref_audio = gr.Audio(
                                    label="1. 上传或录制 3~10 秒清晰人声（无背景音乐效果最好）",
                                    sources=["upload", "microphone"],
                                    type="filepath",
                                )
                                f5_ref_text = gr.Textbox(
                                    label="2. 参考音频里说的话（可留空自动识别，手填准确度更高）",
                                    placeholder="例如：大家好，欢迎来到我的频道。",
                                    lines=2,
                                )
                                f5_gen_text = gr.Textbox(
                                    label="3. 输入想让克隆声音念出的新台词（支持中英文混排）",
                                    placeholder="输入任意旁白、解说词、对白...",
                                    lines=4,
                                )
                                with gr.Row():
                                    f5_speed = gr.Slider(0.6, 1.5, value=1.0, step=0.05, label="语速")
                                    f5_rm_sil = gr.Checkbox(value=False, label="去除多余静音")
                                with gr.Row():
                                    f5_seed = gr.Number(value=42, precision=0, label="随机种子")
                                    f5_rand_seed = gr.Checkbox(value=True, label="🎲 每次随机")
                                f5_btn = gr.Button("🎙️ 一键克隆并合成语音", variant="primary", size="lg")

                            with gr.Column(scale=5):
                                f5_out = gr.Audio(label="克隆合成结果", type="filepath")
                                f5_log = gr.Textbox(label="运行日志", interactive=False, lines=3)
                                send_f5_to_mux_btn = gr.Button("➡️ 发送此配音到「一键配音合成」", variant="secondary")

                    with gr.TabItem("🎭 GPT-SoVITS 高拟真声音克隆（中/英/日 · 可复用云盘权重）"):
                        with gr.Row():
                            with gr.Column(scale=5):
                                gsv_ref_audio = gr.Audio(
                                    label="1. 上传 3~10 秒清晰参考音频",
                                    sources=["upload", "microphone"],
                                    type="filepath",
                                )
                                with gr.Row():
                                    gsv_prompt_text = gr.Textbox(
                                        label="2. 参考音频文本（建议填写以提高相似度）",
                                        placeholder="例如：大家好，欢迎来到我的频道。",
                                        lines=2,
                                    )
                                    gsv_prompt_lang = gr.Dropdown(
                                        choices=["zh", "en", "ja", "yue", "ko"],
                                        value="zh",
                                        label="参考音频语种",
                                    )
                                with gr.Row():
                                    gsv_gen_text = gr.Textbox(
                                        label="3. 要合成的新台词",
                                        placeholder="输入任意中文、英文或中英混排台词...",
                                        lines=4,
                                    )
                                    gsv_text_lang = gr.Dropdown(
                                        choices=["zh", "en", "ja", "yue", "ko", "all_zh", "auto"],
                                        value="zh",
                                        label="目标文本语种",
                                    )
                                gsv_speed = gr.Slider(0.6, 1.5, value=1.0, step=0.05, label="语速")
                                gsv_btn = gr.Button("🎭 GPT-SoVITS 一键克隆合成", variant="primary", size="lg")

                            with gr.Column(scale=5):
                                gsv_out = gr.Audio(label="GPT-SoVITS 合成结果", type="filepath")
                                gsv_log = gr.Textbox(label="运行日志", interactive=False, lines=3)
                                send_gsv_to_mux_btn = gr.Button("➡️ 发送此配音到「一键配音合成」", variant="secondary")

                    with gr.TabItem("🎯 IndexTTS-2 (B站零样本高自然度克隆)"):
                        with gr.Row():
                            with gr.Column(scale=5):
                                idx_ref_audio = gr.Audio(
                                    label="1. 上传 3~10 秒清晰参考音频",
                                    sources=["upload", "microphone"],
                                    type="filepath",
                                )
                                idx_gen_text = gr.Textbox(
                                    label="2. 要合成的新台词",
                                    placeholder="输入中文、英文或长段旁白解说（IndexTTS-2 停顿/重音自然度极高）...",
                                    lines=4,
                                )
                                idx_emo_text = gr.Textbox(
                                    label="3. 情感风格提示词（可选）",
                                    placeholder="可选：如 温柔叙事、激动兴奋、悲伤低沉（留空则自动跟随文本情感）",
                                    lines=2,
                                )
                                idx_btn = gr.Button("🎯 IndexTTS-2 一键克隆合成", variant="primary", size="lg")

                            with gr.Column(scale=5):
                                idx_out = gr.Audio(label="IndexTTS-2 合成结果", type="filepath")
                                idx_log = gr.Textbox(label="运行日志", interactive=False, lines=3)
                                send_idx_to_mux_btn = gr.Button("➡️ 发送此配音到「一键配音合成」", variant="secondary")

                    with gr.TabItem("🗣️ CosyVoice 2 (阿里通义 0.5B · 情感/方言/克隆)"):
                        with gr.Row():
                            with gr.Column(scale=5):
                                cv_ref_audio = gr.Audio(
                                    label="1. 上传 3~10 秒清晰参考音频",
                                    sources=["upload", "microphone"],
                                    type="filepath",
                                )
                                cv_prompt_text = gr.Textbox(
                                    label="2. 参考音频原话文本（指令模式可留空）",
                                    placeholder="例如：希望你以后能够做的比我还好呦。",
                                    lines=2,
                                )
                                cv_gen_text = gr.Textbox(
                                    label="3. 要合成的新台词",
                                    placeholder="输入任意中文、英文或带方言/情绪的台词...",
                                    lines=4,
                                )
                                cv_instruct_text = gr.Textbox(
                                    label="4. 情感/方言指令（可选，填写后自动走 Instruct2 控制）",
                                    placeholder="例如：用四川话说 / 用开心激动的语气说 / 小声温柔地说",
                                    lines=2,
                                )
                                cv_speed = gr.Slider(0.6, 1.5, value=1.0, step=0.05, label="语速")
                                cv_btn = gr.Button("🗣️ CosyVoice 2 一键合成", variant="primary", size="lg")

                            with gr.Column(scale=5):
                                cv_out = gr.Audio(label="CosyVoice 2 合成结果", type="filepath")
                                cv_log = gr.Textbox(label="运行日志", interactive=False, lines=3)
                                send_cv_to_mux_btn = gr.Button("➡️ 发送此配音到「一键配音合成」", variant="secondary")

                    with gr.TabItem("⚡ Edge-TTS 微软主播配音（0显存 · 免参考音秒出）"):
                        with gr.Row():
                            with gr.Column(scale=5):
                                edge_voice = gr.Dropdown(
                                    choices=list(EDGE_VOICES.keys()),
                                    value=list(EDGE_VOICES.keys())[0],
                                    label="选择主播音色",
                                )
                                edge_text = gr.Textbox(
                                    label="输入配音文案",
                                    value="欢迎使用 EasyColab 免费 T4 多模态创作工作台，现在可以一键生成高清图片、创意视频和自然语音配音！",
                                    lines=5,
                                )
                                with gr.Row():
                                    edge_rate = gr.Slider(-50, 50, value=0, step=5, label="语速调节 (%)")
                                    edge_pitch = gr.Slider(-20, 20, value=0, step=2, label="音调调节 (Hz)")
                                edge_btn = gr.Button("⚡ 1秒生成主播配音", variant="primary", size="lg")

                            with gr.Column(scale=5):
                                edge_out = gr.Audio(label="主播配音结果", type="filepath")
                                edge_log = gr.Textbox(label="运行日志", interactive=False, lines=3)
                                send_edge_to_mux_btn = gr.Button("➡️ 发送此配音到「一键配音合成」", variant="secondary")

            # ==================================================================
            # Tab 4: 一键音视频合成（让免费 T4 也能产出完整有声视频）
            # ==================================================================
            with gr.TabItem("🎞️ 一键配音合成 (视频+人声+BGM)", id="tab_mux"):
                gr.Markdown("把 **AI 生成的无声视频** + **F5-TTS/Edge-TTS 配音** + 可选 **背景音乐 BGM** 一键合成为带声音的成品 MP4。")
                with gr.Row():
                    with gr.Column(scale=5):
                        mux_video = gr.Video(label="1. 输入视频（可由视频页一键发送，或直接上传）", height=240)
                        mux_voice = gr.Audio(label="2. 人声配音（可由语音页一键发送，或上传）", type="filepath")
                        mux_bgm = gr.Audio(label="3. 背景音乐 BGM（可选）", type="filepath")
                        with gr.Row():
                            mux_voice_vol = gr.Slider(0.0, 2.0, value=1.0, step=0.1, label="人声音量")
                            mux_bgm_vol = gr.Slider(0.0, 1.5, value=0.25, step=0.05, label="BGM 音量")
                        mux_loop = gr.Checkbox(
                            value=True,
                            label="当配音比视频长时，自动循环视频画面对齐配音时长",
                        )
                        mux_btn = gr.Button("🎬 一键合成有声视频 (MP4)", variant="primary", size="lg")

                    with gr.Column(scale=5):
                        mux_out = gr.Video(label="成品有声视频预览（请打开音量播放）", height=420, autoplay=True)
                        mux_log = gr.Textbox(label="合成日志", interactive=False, lines=4)

            # ==================================================================
            # Tab 5: 作品库与清理
            # ==================================================================
            with gr.TabItem("🗂️ 作品库 & 显存工具", id="tab_gallery"):
                refresh_gal_btn = gr.Button("🔄 刷新作品库", variant="secondary")
                gal_summary = gr.Markdown()
                with gr.Row():
                    gal_imgs = gr.Gallery(label="最近生成的图片", columns=4, height=340)
                    gal_vids = gr.Gallery(label="最近生成的视频与有声成品", columns=2, height=340)

        # ======================================================================
        # 事件绑定
        # ======================================================================
        refresh_status_btn.click(fn=get_system_status_md, outputs=status_md, api_name="get_status")
        unload_vram_btn.click(
            fn=lambda: (MODEL_MANAGER.unload(), get_system_status_md()),
            outputs=[img_log, status_md],
            api_name="unload_vram",
        )
        # 桌面端一键拉取远端日志（含完整 traceback），排查生图失败用
        gr.Button("📥 拉取远端日志").click(
            fn=get_recent_log,
            inputs=gr.Number(value=200, visible=False),
            outputs=gr.Textbox(label="远端日志", visible=False),
            api_name="get_recent_log",
        )
        # 桌面端闲置定时关闭远端服务（节约 Kaggle 每周额度）
        gr.Button("🛑 远端关机释放", visible=False).click(
            fn=shutdown_remote_server,
            outputs=gr.Textbox(label="关机状态", visible=False),
            api_name="shutdown_server",
        )
        # 桌面端同步闲置时间到云端独立看门狗（断网/关闭软件后云端仍会自动关机）
        gr.Button("⏱️ 设置云端闲置关机", visible=False).click(
            fn=set_idle_timeout,
            inputs=gr.Number(value=30, visible=False),
            outputs=gr.Textbox(label="闲置设置状态", visible=False),
            api_name="set_idle_timeout",
        )

        img_model.change(fn=on_image_model_change, inputs=img_model, outputs=[img_steps, img_cfg, img_model_desc])
        img_gen_btn.click(
            fn=generate_image,
            inputs=[img_model, img_prompt, img_neg, img_ratio, img_steps, img_cfg, img_seed, img_rand_seed],
            outputs=[img_out, img_log, img_seed, status_md],
            api_name="generate_image",
        )

        # 一键发送图片到 I2V
        def _send_to_i2v(img_path):
            if not img_path or not os.path.isfile(img_path):
                return gr.update(), gr.update(), gr.update(), gr.update()
            return (
                "LTX-Video 2B (首帧图生视频 · I2V)",
                gr.update(value=Image.open(img_path).convert("RGB"), visible=True),
                gr.update(selected="tab_vid"),
                "💡 已自动切换至 LTX-Video 图生视频模式并载入首帧参考图！",
            )

        send_img_to_i2v_btn.click(
            fn=_send_to_i2v,
            inputs=img_out,
            outputs=[vid_model, vid_init_img, main_tabs, vid_model_desc],
        )

        vid_model.change(
            fn=on_video_model_change,
            inputs=vid_model,
            outputs=[vid_steps, vid_cfg, vid_fps, vid_init_img, vid_model_desc],
        )
        vid_gen_btn.click(
            fn=generate_video,
            inputs=[
                vid_model,
                vid_prompt,
                vid_neg,
                vid_init_img,
                vid_res,
                vid_frames,
                vid_steps,
                vid_cfg,
                vid_fps,
                vid_seed,
                vid_rand_seed,
            ],
            outputs=[vid_out, vid_log, vid_seed, status_md],
            api_name="generate_video",
        )

        send_vid_to_mux_btn.click(
            fn=lambda vp: (vp, gr.update(selected="tab_mux")),
            inputs=vid_out,
            outputs=[mux_video, main_tabs],
        )

        f5_btn.click(
            fn=generate_f5_tts,
            inputs=[f5_ref_audio, f5_ref_text, f5_gen_text, f5_speed, f5_rm_sil, f5_seed, f5_rand_seed],
            outputs=[f5_out, f5_log, f5_seed, status_md],
            api_name="generate_f5_tts",
        )
        send_f5_to_mux_btn.click(
            fn=lambda ap: (ap, gr.update(selected="tab_mux")),
            inputs=f5_out,
            outputs=[mux_voice, main_tabs],
        )

        edge_btn.click(
            fn=generate_edge_tts,
            inputs=[edge_text, edge_voice, edge_rate, edge_pitch],
            outputs=[edge_out, edge_log, status_md],
            api_name="generate_edge_tts",
        )
        send_edge_to_mux_btn.click(
            fn=lambda ap: (ap, gr.update(selected="tab_mux")),
            inputs=edge_out,
            outputs=[mux_voice, main_tabs],
        )

        gsv_btn.click(
            fn=generate_gpt_sovits,
            inputs=[gsv_ref_audio, gsv_prompt_text, gsv_prompt_lang, gsv_gen_text, gsv_text_lang, gsv_speed],
            outputs=[gsv_out, gsv_log, status_md],
            api_name="generate_gpt_sovits",
        )
        send_gsv_to_mux_btn.click(
            fn=lambda ap: (ap, gr.update(selected="tab_mux")),
            inputs=gsv_out,
            outputs=[mux_voice, main_tabs],
        )

        idx_btn.click(
            fn=generate_indextts2,
            inputs=[idx_ref_audio, idx_gen_text, idx_emo_text],
            outputs=[idx_out, idx_log, status_md],
            api_name="generate_indextts2",
        )
        send_idx_to_mux_btn.click(
            fn=lambda ap: (ap, gr.update(selected="tab_mux")),
            inputs=idx_out,
            outputs=[mux_voice, main_tabs],
        )

        cv_btn.click(
            fn=generate_cosyvoice2,
            inputs=[cv_ref_audio, cv_prompt_text, cv_gen_text, cv_instruct_text, cv_speed],
            outputs=[cv_out, cv_log, status_md],
            api_name="generate_cosyvoice2",
        )
        send_cv_to_mux_btn.click(
            fn=lambda ap: (ap, gr.update(selected="tab_mux")),
            inputs=cv_out,
            outputs=[mux_voice, main_tabs],
        )

        mux_btn.click(
            fn=mux_video_audio,
            inputs=[mux_video, mux_voice, mux_bgm, mux_voice_vol, mux_bgm_vol, mux_loop],
            outputs=[mux_out, mux_log],
            api_name="mux_video_audio",
        )

        refresh_gal_btn.click(fn=list_gallery_files, outputs=[gal_imgs, gal_vids, gal_summary])
        demo.load(fn=list_gallery_files, outputs=[gal_imgs, gal_vids, gal_summary])

    return demo


def _mount_ec_http_api(app) -> None:
    """挂载轻量原生 HTTP + SSE 接口到 Gradio FastAPI 实例，供桌面端与 MCP Server 绕开 Gradio 队列 404 并实时拉流。"""
    if app is None or getattr(app, "_ec_api_mounted", False):
        return
    try:
        from fastapi import Body, HTTPException
        from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
    except Exception as e:
        _log_line(f"⚠️ 无法挂载 /ec HTTP/SSE 接口：{e}")
        return

    @app.get("/ec/health")
    def ec_health():
        gpu_ok = torch.cuda.is_available()
        vram_used = 0.0
        vram_total = 0.0
        gpu_name = "CPU"
        if gpu_ok:
            try:
                gpu_name = torch.cuda.get_device_name(0)
                vram_used = round(torch.cuda.memory_allocated(0) / (1024**3), 2)
                vram_total = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
            except Exception:
                pass
        return JSONResponse(
            {
                "ok": True,
                "protocol": "ec-http-v1",
                "gpu": gpu_name,
                "rocm": IS_ROCM,
                "vram_used_gb": vram_used,
                "vram_total_gb": vram_total,
                "current_model": MODEL_MANAGER.current_key or "",
                "uptime_sec": round(time.time() - _SERVER_START_TS, 1),
                "progress": _get_progress_snapshot(),
                "status_md": get_system_status_md(),
            }
        )

    @app.get("/ec/progress")
    def ec_progress():
        return JSONResponse(_get_progress_snapshot())

    @app.get("/ec/events")
    async def ec_events():
        async def _gen():
            last_payload = ""
            heartbeat_ts = 0.0
            while True:
                snap = _get_progress_snapshot()
                data_str = json.dumps(snap, ensure_ascii=False)
                now = time.time()
                if data_str != last_payload or (now - heartbeat_ts) >= 5.0:
                    last_payload = data_str
                    heartbeat_ts = now
                    yield f"event: progress\ndata: {data_str}\n\n"
                await asyncio.sleep(0.5)

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/ec/logs")
    def ec_logs(lines: int = 120):
        return JSONResponse({"ok": True, "log": get_recent_log(lines)})

    @app.get("/ec/models")
    def ec_models():
        return JSONResponse(
            {
                "ok": True,
                "image_models": [
                    {
                        "label": label,
                        "key": cfg["key"],
                        "repo": cfg["repo"],
                        "steps": cfg["steps"],
                        "cfg": cfg["cfg"],
                        "desc": cfg["desc"],
                    }
                    for label, cfg in IMAGE_MODELS.items()
                ],
                "ratios": list(IMAGE_RATIOS.keys()),
            }
        )

    @app.post("/ec/unload_vram")
    def ec_unload_vram():
        MODEL_MANAGER.unload()
        return JSONResponse({"ok": True, "message": "显存已释放", "status_md": get_system_status_md()})

    @app.post("/ec/generate_image")
    def ec_generate_image(payload: Dict[str, Any] = Body(...)):
        model_label = str(payload.get("model_label") or "").strip()
        if model_label not in IMAGE_MODELS:
            # 支持按 key 或模糊前缀匹配（方便 MCP/自动化调用）
            low = model_label.lower()
            matched = None
            for lbl, cfg in IMAGE_MODELS.items():
                if low == cfg["key"].lower() or (low and low in lbl.lower()):
                    matched = lbl
                    break
            if not matched:
                matched = next(iter(IMAGE_MODELS.keys()))
            model_label = matched
        cfg = IMAGE_MODELS[model_label]
        prompt = str(payload.get("prompt") or "").strip()
        neg_prompt = str(payload.get("neg_prompt") or "")
        ratio_label = str(payload.get("ratio_label") or "1:1 方形 (1024 × 1024)")
        if ratio_label not in IMAGE_RATIOS:
            ratio_label = "1:1 方形 (1024 × 1024)"
        steps = int(payload.get("steps") or cfg["steps"])
        cfg_scale = float(payload.get("cfg_scale") if payload.get("cfg_scale") is not None else cfg["cfg"])
        seed = int(payload.get("seed") or 42)
        randomize_seed = bool(payload.get("randomize_seed", True))
        t0 = time.time()
        out_path, log_txt, used_seed, status_md = generate_image(
            model_label,
            prompt,
            neg_prompt,
            ratio_label,
            steps,
            cfg_scale,
            seed,
            randomize_seed,
            progress=lambda *a, **k: None,
        )
        if not out_path or not os.path.isfile(out_path):
            return JSONResponse(
                {"ok": False, "error": log_txt, "seed": used_seed, "status_md": status_md},
                status_code=500,
            )
        rel_name = os.path.relpath(out_path, OUTPUT_DIR).replace("\\", "/")
        return JSONResponse(
            {
                "ok": True,
                "model_label": model_label,
                "path": out_path,
                "rel_path": rel_name,
                "artifact_url": f"/ec/artifact?path={rel_name}",
                "seed": used_seed,
                "elapsed_sec": round(time.time() - t0, 2),
                "log": log_txt,
                "status_md": status_md,
            }
        )

    @app.get("/ec/artifact")
    def ec_artifact(path: str):
        clean_rel = str(path or "").lstrip("/\\")
        cand = os.path.abspath(os.path.join(OUTPUT_DIR, clean_rel))
        out_root = os.path.abspath(OUTPUT_DIR)
        try:
            if os.path.commonpath([out_root, cand]) != out_root:
                raise HTTPException(status_code=403, detail="Forbidden path")
        except ValueError:
            raise HTTPException(status_code=403, detail="Forbidden path")
        if not os.path.isfile(cand):
            raise HTTPException(status_code=404, detail="Artifact not found")
        return FileResponse(cand, filename=os.path.basename(cand))

    app._ec_api_mounted = True
    _log_line("✅ 已挂载原生 HTTP/SSE 接口：/ec/health, /ec/progress, /ec/events, /ec/generate_image, /ec/artifact")


def main():
    _start_idle_watchdog()
    ui = build_ui()
    ui.queue(default_concurrency_limit=1)

    share_enabled = os.environ.get("EASYCOLAB_NO_SHARE", "0") != "1"
    server_port = int(os.environ.get("EASYCOLAB_PORT", "7860") or "7860")
    launch_sig = inspect.signature(ui.launch)
    launch_kwargs: Dict[str, Any] = {
        "server_name": "0.0.0.0",
        "server_port": server_port,
        "share": share_enabled,
        "inline": False,
        "allowed_paths": [OUTPUT_DIR, BASE_DIR, tempfile.gettempdir()],
    }
    if "prevent_thread_lock" in launch_sig.parameters:
        launch_kwargs["prevent_thread_lock"] = True
    if "css" in launch_sig.parameters:
        launch_kwargs["css"] = CUSTOM_CSS

    print("\n" + "=" * 72)
    if share_enabled:
        print("🚀 EasyKaggle-T4 Studio 正在启动公网访问链接（*.gradio.live）...")
    else:
        print(f"🚀 EasyKaggle-T4 Studio 本地服务已监听 0.0.0.0:{server_port}（由外部隧道暴露公网）...")
    print("=" * 72 + "\n")
    launched = ui.launch(**launch_kwargs)
    fast_app = getattr(ui, "app", None)
    if fast_app is None and isinstance(launched, tuple) and launched:
        fast_app = launched[0]
    _mount_ec_http_api(fast_app)
    if launch_kwargs.get("prevent_thread_lock"):
        if hasattr(ui, "block_thread"):
            ui.block_thread()
        else:
            try:
                while True:
                    time.sleep(1.0)
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
