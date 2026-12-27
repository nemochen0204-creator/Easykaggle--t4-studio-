"""GPU inference backend (lazy torch/diffusers imports; zero Gradio dependency)."""

from __future__ import annotations

import asyncio
import functools
import gc
import inspect
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Callable, Dict, Optional, Tuple

from easycolab.core.registry import EDGE_VOICES, ImageModelSpec, VideoModelSpec

from .jobs import TaskCancelledError
from .service import TaskExecutionResult


def detect_cloud_env() -> Dict[str, Any]:
    use_drive = os.path.isdir("/content/drive/MyDrive")
    is_kaggle = os.path.isdir("/kaggle/working")
    is_modelscope = (
        os.path.isdir("/mnt/workspace")
        or bool(os.environ.get("MODELSCOPE_ENVIRONMENT"))
        or bool(os.environ.get("DSW_INSTANCE_ID"))
    )
    is_radeon = (not is_modelscope) and os.path.isdir("/workspace") and (
        os.path.exists("/var/run/secrets/frp-self-service/install") or bool(os.environ.get("FRP_BROKER_URL"))
    )
    if use_drive:
        base_dir = "/content/drive/MyDrive/EasyColab_T4"
    elif is_kaggle:
        base_dir = "/kaggle/working/EasyColab_T4"
    elif is_modelscope:
        base_dir = "/mnt/workspace/EasyColab_T4"
    elif is_radeon:
        base_dir = "/workspace/EasyColab_T4"
    else:
        base_dir = os.path.abspath("./EasyColab_T4_Data")

    if os.path.isdir("/content"):
        log_file = "/content/app.log"
    elif is_kaggle:
        log_file = "/kaggle/working/app.log"
    elif is_modelscope:
        log_file = "/mnt/workspace/app.log"
    elif is_radeon:
        log_file = "/workspace/app.log"
    else:
        log_file = os.path.join(base_dir, "app.log")

    return {
        "use_drive": use_drive,
        "is_kaggle": is_kaggle,
        "is_modelscope": is_modelscope,
        "is_radeon": is_radeon,
        "base_dir": base_dir,
        "log_file": log_file,
    }


def _timestamp_name(prefix: str, ext: str) -> str:
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.{ext.lstrip('.')}"


def _is_corrupt_safetensors_err(e: BaseException) -> bool:
    msg = str(e).lower()
    if "could not find" in msg or "no such file" in msg:
        return False
    return (
        ("header too large" in msg)
        or ("deserializing header" in msg)
        or ("safetensorserror" in type(e).__name__.lower())
    )


def _purge_hf_repo_cache(repo_id: str) -> None:
    hf_home = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    hub_dir = os.path.join(hf_home, "hub")
    repo_folder = os.path.join(hub_dir, "models--" + repo_id.replace("/", "--"))
    if os.path.isdir(repo_folder):
        shutil.rmtree(repo_folder, ignore_errors=True)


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
def _watch_download_progress(model_label: str, progress_cb: Callable[..., None]):
    stop_ev = threading.Event()
    base_bytes = _hf_cache_dir_bytes()

    def _poll() -> None:
        while not stop_ev.wait(1.2):
            cur = _hf_cache_dir_bytes()
            delta_mb = max(0.0, (cur - base_bytes) / (1024 * 1024))
            if delta_mb >= 1.0:
                size_str = f"{delta_mb / 1024:.2f} GB" if delta_mb >= 1024 else f"{delta_mb:.0f} MB"
                progress_cb(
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


def _align_frames(num_frames: int, model_key: str) -> int:
    n = max(17, int(num_frames))
    if model_key == "vid_wan21_1_3b":
        k = max(4, round((n - 1) / 4))
        return 4 * k + 1
    k = max(2, round((n - 1) / 8))
    return 8 * k + 1


def _align_dim(val: int, step: int = 32) -> int:
    return max(256, (int(val) // step) * step)


def _ffmpeg_bin() -> str:
    sys_ff = shutil.which("ffmpeg")
    if sys_ff:
        return sys_ff
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


class T4ModelManager:
    """Multi-slot VRAM manager that isolates visual & audio models on high-VRAM or multi-GPU hosts."""

    def __init__(self, torch_mod: Any, is_high_vram_fn: Callable[[], bool]) -> None:
        self._torch = torch_mod
        self._is_high_vram = is_high_vram_fn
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
        if self._torch is not None and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()
            self._torch.cuda.ipc_collect()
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

    def get_or_load(self, key: str, loader_fn: Callable[[], Any], slot: str = "visual") -> Any:
        can_isolate = (
            self._torch is not None
            and self._torch.cuda.is_available()
            and (self._torch.cuda.device_count() >= 2 or self._is_high_vram())
        )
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


class RealGpuBackend:
    """Production ML backend backed by PyTorch/Diffusers/TTS/FFmpeg."""

    def __init__(self, env_info: Optional[Dict[str, Any]] = None, log_fn: Optional[Callable[[str], None]] = None) -> None:
        self.env = env_info or detect_cloud_env()
        self._log = log_fn or (lambda _m: None)
        self._torch_cached: Any = None
        self._torch_checked = False
        self._configure_env()
        self.models = T4ModelManager(self._get_torch(), self._is_high_vram)

    def _get_torch(self) -> Any:
        if not self._torch_checked:
            self._torch_checked = True
            try:
                import torch

                self._torch_cached = torch
            except Exception:
                self._torch_cached = None
        return self._torch_cached

    def _configure_env(self) -> None:
        torch = self._get_torch()
        is_rocm = bool(getattr(torch.version, "hip", None)) if torch is not None else False
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = (
            "0" if self.env["use_drive"] else os.environ.get("HF_HUB_ENABLE_HF_TRANSFER", "1")
        )
        if self.env["is_modelscope"] or self.env["is_radeon"] or is_rocm:
            os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        if not is_rocm:
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

    @property
    def is_rocm(self) -> bool:
        t = self._get_torch()
        return bool(getattr(t.version, "hip", None)) if t is not None else False

    def _gpu_total_vram_gb(self) -> float:
        t = self._get_torch()
        if t is None or not t.cuda.is_available():
            return 0.0
        try:
            return t.cuda.get_device_properties(0).total_memory / (1024**3)
        except Exception:
            return 0.0

    def _is_high_vram(self) -> bool:
        return self._gpu_total_vram_gb() >= 46.0

    def _use_full_bf16(self) -> bool:
        return self.is_rocm or self._is_high_vram()

    def _is_turing_or_older(self) -> bool:
        if self.is_rocm:
            return False
        t = self._get_torch()
        if t is None or not t.cuda.is_available():
            return True
        major, _ = t.cuda.get_device_capability(0)
        return major < 8

    def _audio_device(self) -> str:
        t = self._get_torch()
        if t is not None and t.cuda.is_available():
            return "cuda:1" if t.cuda.device_count() >= 2 else "cuda:0"
        return "cpu"

    # ------------------------------------------------------------------
    # InferenceBackend protocol methods
    # ------------------------------------------------------------------
    def gpu_info(self) -> Dict[str, Any]:
        t = self._get_torch()
        if t is not None and t.cuda.is_available():
            try:
                return {
                    "gpu": t.cuda.get_device_name(0),
                    "gpu_count": t.cuda.device_count(),
                    "rocm": self.is_rocm,
                    "vram_used_gb": round(t.cuda.memory_allocated(0) / (1024**3), 2),
                    "vram_total_gb": round(t.cuda.get_device_properties(0).total_memory / (1024**3), 1),
                }
            except Exception:
                pass
        return {"gpu": "CPU", "gpu_count": 0, "rocm": self.is_rocm, "vram_used_gb": 0.0, "vram_total_gb": 0.0}

    def current_model_key(self) -> str:
        return self.models.current_key or ""

    def system_status_md(self, *, idle_minutes: int, output_dir: str) -> str:
        t = self._get_torch()
        try:
            import psutil

            vm = psutil.virtual_memory()
            ram_line = f"`{vm.used / (1024**3):.2f} / {vm.total / (1024**3):.1f} GB`"
        except Exception:
            ram_line = "`N/A`"
        try:
            disk_free = shutil.disk_usage(output_dir).free / (1024**3)
            disk_line = f"`{disk_free:.1f} GB`"
        except Exception:
            disk_line = "`N/A`"

        if t is not None and t.cuda.is_available():
            gpu_count = t.cuda.device_count()
            backend_tag = f"ROCm {t.version.hip}" if self.is_rocm else f"CUDA {t.version.cuda or ''}".strip()
            mode_tag = " · 满血 BF16" if self._use_full_bf16() else ""
            if gpu_count > 1:
                parts = []
                for i in range(gpu_count):
                    gname = t.cuda.get_device_name(i)
                    valloc = t.cuda.memory_allocated(i) / (1024**3)
                    vtot = t.cuda.get_device_properties(i).total_memory / (1024**3)
                    parts.append(f"`GPU{i} {gname}: {valloc:.2f}/{vtot:.1f}GB`")
                gpu_line = f"**GPU (×{gpu_count} · {backend_tag}{mode_tag})**: " + " ｜ ".join(parts)
            else:
                gpu_name = t.cuda.get_device_name(0)
                vram_alloc = t.cuda.memory_allocated(0) / (1024**3)
                vram_res = t.cuda.memory_reserved(0) / (1024**3)
                vram_total = t.cuda.get_device_properties(0).total_memory / (1024**3)
                gpu_line = f"**GPU ({backend_tag}{mode_tag})**: `{gpu_name}` ｜ 显存占用: `{vram_alloc:.2f} / {vram_total:.1f} GB` (预留 `{vram_res:.2f} GB`)"
        else:
            gpu_line = "**GPU**: `未检测到 GPU（请在云端切换至 GPU / AMD ROCm 实例）`"

        loaded = self.models.current_key or "未加载（空闲）"
        idle_tag = f"{idle_minutes} 分钟" if idle_minutes > 0 else "已关闭"
        if self.env["use_drive"]:
            drive_tag = "已挂载 Google Drive 持久化"
        elif self.env["is_kaggle"]:
            drive_tag = "Kaggle 工作目录 (/kaggle/working · 桌面端自动回传本地)"
        elif self.env["is_modelscope"]:
            drive_tag = "魔搭持久工作区 (/mnt/workspace · 桌面端自动回传本地)"
        elif self.env["is_radeon"]:
            drive_tag = "Radeon Cloud 工作区 (/workspace · W7900D rc-tunnel)"
        else:
            drive_tag = "本地目录"
        return (
            f"{gpu_line}\n\n"
            f"**系统内存**: {ram_line} ｜ "
            f"**可用磁盘**: {disk_line} ｜ "
            f"**当前常驻模型**: `{loaded}` ｜ "
            f"**存储**: `{drive_tag}` ｜ "
            f"**云端闲置关机**: `{idle_tag}`"
        )

    def unload_vram(self) -> str:
        return self.models.unload()

    # ------------------------------------------------------------------
    # Image Generation
    # ------------------------------------------------------------------
    def _load_image_pipeline(self, spec: ImageModelSpec) -> Any:
        try:
            return self._load_image_pipeline_inner(spec, force_download=False)
        except Exception as e:
            if _is_corrupt_safetensors_err(e):
                _purge_hf_repo_cache(spec.repo)
                if spec.full_bf16_repo:
                    _purge_hf_repo_cache(spec.full_bf16_repo)
                return self._load_image_pipeline_inner(spec, force_download=True)
            raise

    def _load_image_pipeline_inner(self, spec: ImageModelSpec, force_download: bool = False) -> Any:
        torch = self._get_torch()
        key = spec.server_key
        repo = spec.repo

        if key == "img_flux2_klein":
            import diffusers

            factory = getattr(diffusers, "Flux2KleinPipeline", None)
            if factory is None:
                raise RuntimeError(
                    f"❌ 当前 diffusers 版本 ({getattr(diffusers, '__version__', '?')}) 尚未包含 Flux2KleinPipeline，"
                    "请升级云端依赖：pip install -U 'diffusers>=0.41.0' transformers accelerate"
                )
            dtype = torch.bfloat16 if self._use_full_bf16() else torch.float16
            load_kwargs: Dict[str, Any] = {
                "torch_dtype": dtype,
                "low_cpu_mem_usage": True,
                "force_download": force_download,
            }
            used_dev_map = False
            if (not self._is_high_vram()) and torch.cuda.device_count() >= 2:
                load_kwargs["device_map"] = "balanced"
                used_dev_map = True
            self._log(f"🚀 加载 FLUX.2 Klein 4B ({repo}, dtype={dtype}, device_map={load_kwargs.get('device_map')})")
            try:
                pipe = factory.from_pretrained(repo, **load_kwargs)
            except (NotImplementedError, ValueError, RuntimeError) as dm_err:
                if not used_dev_map:
                    raise
                self._log(f"⚠️ FLUX.2 Klein device_map=balanced 回退为 CPU offload: {dm_err}")
                load_kwargs.pop("device_map", None)
                used_dev_map = False
                pipe = factory.from_pretrained(repo, **load_kwargs)
            if not used_dev_map:
                if self._is_high_vram():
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
                    "请升级 diffusers>=0.41.0"
                )
            self._log(f"🚀 加载 Qwen-Image 2.1 Turbo ({repo}, BF16)")
            pipe = factory.from_pretrained(
                repo, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, force_download=force_download
            )
            if self._gpu_total_vram_gb() >= 44:
                try:
                    pipe.to("cuda")
                except torch.cuda.OutOfMemoryError:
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
            self._log(f"🚀 加载 SANA-Sprint 1.6B ({repo}, BF16)")
            pipe = factory.from_pretrained(
                repo, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, force_download=force_download
            )
            if self._is_turing_or_older() and getattr(pipe, "vae", None) is not None:
                pipe.vae.to(dtype=torch.float32)
                orig_dec = pipe.vae.decode

                @functools.wraps(orig_dec)
                def _decode_fp32(z, *a, **kw):
                    if hasattr(z, "dtype") and z.dtype != torch.float32:
                        z = z.to(dtype=torch.float32)
                    return orig_dec(z, *a, **kw)

                pipe.vae.decode = _decode_fp32
            if self._is_high_vram():
                pipe.to("cuda")
            else:
                pipe.enable_model_cpu_offload()
            return pipe

        if key == "img_z_image_turbo":
            from diffusers import ZImagePipeline

            if self._use_full_bf16():
                full_repo = spec.full_bf16_repo or "Tongyi-MAI/Z-Image-Turbo"
                self._log(f"🚀 大显存/ROCm 模式：加载满血原版 {full_repo} (BF16)")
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

            from sdnq import SDNQConfig  # noqa: F401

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

            if self._use_full_bf16():
                self._log(f"🚀 大显存/ROCm 模式：加载满血原版 {repo} (BF16)")
                try:
                    pipe = FluxPipeline.from_pretrained(
                        repo, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, force_download=force_download
                    )
                except Exception as e:
                    err_l = str(e).lower()
                    if key == "img_flux_dev" and any(x in err_l for x in ("401", "403", "gated", "restricted", "token")):
                        raise RuntimeError("❌ FLUX.1-dev 需要授权 HF_TOKEN，或改用免鉴权的 FLUX.1-schnell！") from e
                    raise
                if self._is_high_vram():
                    pipe.to("cuda")
                else:
                    if hasattr(pipe, "vae") and pipe.vae is not None and hasattr(pipe.vae, "enable_tiling"):
                        pipe.vae.enable_tiling()
                    pipe.enable_model_cpu_offload()
                return pipe

            from diffusers import BitsAndBytesConfig as DiffusersBnBConfig, FluxTransformer2DModel
            from transformers import BitsAndBytesConfig as TransformersBnBConfig, T5EncoderModel

            compute_dtype = torch.float16 if self._is_turing_or_older() else torch.bfloat16
            df_bnb = DiffusersBnBConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=compute_dtype)
            tf_bnb = TransformersBnBConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=compute_dtype)
            try:
                transformer = FluxTransformer2DModel.from_pretrained(
                    repo, subfolder="transformer", quantization_config=df_bnb, torch_dtype=compute_dtype,
                    low_cpu_mem_usage=True, force_download=force_download,
                )
                text_encoder_2 = T5EncoderModel.from_pretrained(
                    repo, subfolder="text_encoder_2", quantization_config=tf_bnb, torch_dtype=compute_dtype,
                    low_cpu_mem_usage=True, force_download=force_download,
                )
                pipe = FluxPipeline.from_pretrained(
                    repo, transformer=transformer, text_encoder_2=text_encoder_2,
                    torch_dtype=compute_dtype, low_cpu_mem_usage=True, force_download=force_download,
                )
            except Exception as e:
                err_l = str(e).lower()
                if key == "img_flux_dev" and any(x in err_l for x in ("401", "403", "gated", "restricted", "token")):
                    raise RuntimeError("❌ FLUX.1-dev 需要授权 HF_TOKEN，或改用免鉴权的 FLUX.1-schnell！") from e
                raise
            if hasattr(pipe, "vae") and pipe.vae is not None and hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()
            pipe.enable_model_cpu_offload()
            return pipe

        if key == "img_kolors":
            from diffusers import KolorsPipeline

            pipe = KolorsPipeline.from_pretrained(
                repo, torch_dtype=torch.float16, variant="fp16", low_cpu_mem_usage=True, force_download=force_download
            )
            if self._is_high_vram():
                pipe.to("cuda")
            else:
                if hasattr(pipe, "enable_vae_tiling"):
                    pipe.enable_vae_tiling()
                pipe.enable_model_cpu_offload()
            return pipe

        from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLPipeline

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
                pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
            try:
                unet_dtype = pipe.unet.dtype
            except Exception:
                unet_dtype = torch.float16
            if hasattr(pipe, "vae") and pipe.vae is not None:
                try:
                    pipe.vae.to(dtype=unet_dtype)
                except Exception:
                    pass
            if offload:
                pipe.enable_model_cpu_offload()
            else:
                pipe.to("cuda")
            if hasattr(pipe, "enable_vae_tiling"):
                pipe.enable_vae_tiling()
            if (not self._is_high_vram()) and (not self.is_rocm) and hasattr(pipe, "enable_attention_slicing"):
                try:
                    pipe.enable_attention_slicing("auto")
                except Exception:
                    pass
            return pipe

        try:
            return _build(use_variant=True, offload=False)
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            return _build(use_variant=True, offload=True)
        except Exception as e:
            if _is_corrupt_safetensors_err(e):
                raise
            try:
                return _build(use_variant=False, offload=False)
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                return _build(use_variant=False, offload=True)

    def generate_image(
        self,
        params: Dict[str, Any],
        output_dir: str,
        progress_cb: Callable[..., None],
        cancel_event: threading.Event,
    ) -> TaskExecutionResult:
        torch = self._get_torch()
        if torch is None or not torch.cuda.is_available():
            raise RuntimeError("未检测到 GPU！请在云端切换至 GPU / AMD ROCm 实例。")

        spec: ImageModelSpec = params["model_spec"]
        prompt = params["prompt"]
        neg_prompt = params.get("neg_prompt") or ""
        width = int(params["width"])
        height = int(params["height"])
        total_steps = max(1, int(params["steps"]))
        cfg_scale = float(params["cfg_scale"])
        use_seed = int(time.time() * 1000) % (2**31 - 1) if params.get("randomize_seed", True) else int(params.get("seed") or 42)
        t0 = time.time()

        progress_cb(
            phase="loading",
            model=spec.api_label,
            step=0,
            total_steps=total_steps,
            percent=6,
            detail=f"正在准备 {spec.api_label}（首次使用将自动下载权重）...",
        )
        with _watch_download_progress(spec.api_label, progress_cb):
            pipe = self.models.get_or_load(spec.server_key, lambda: self._load_image_pipeline(spec), slot="visual")

        if cancel_event.is_set():
            raise TaskCancelledError("任务在模型加载完成后被取消")

        def _run(cur_w: int, cur_h: int):
            mkey = spec.server_key
            is_flux1 = mkey in ("img_flux_schnell", "img_flux_dev")
            is_modern_dit = mkey in ("img_flux2_klein", "img_qwen_image_21", "img_sana_sprint", "img_z_image_turbo")
            gen_device = "cpu" if (is_flux1 or is_modern_dit) else "cuda"
            generator = torch.Generator(device=gen_device).manual_seed(use_seed)

            try:
                call_params = set(inspect.signature(pipe.__call__).parameters.keys())
            except Exception:
                call_params = set()

            kwargs: Dict[str, Any] = dict(
                prompt=prompt,
                width=cur_w,
                height=cur_h,
                num_inference_steps=total_steps,
                generator=generator,
            )
            if mkey == "img_qwen_image_21" and "true_cfg_scale" in call_params:
                kwargs["true_cfg_scale"] = cfg_scale
                if cfg_scale > 1.0 and neg_prompt.strip() and "negative_prompt" in call_params:
                    kwargs["negative_prompt"] = neg_prompt.strip()
            else:
                if (not call_params) or ("guidance_scale" in call_params):
                    kwargs["guidance_scale"] = cfg_scale
                if is_flux1 and ((not call_params) or ("max_sequence_length" in call_params)):
                    kwargs["max_sequence_length"] = 256 if mkey == "img_flux_schnell" else 512
                elif (
                    mkey not in ("img_z_image_turbo", "img_flux2_klein", "img_sana_sprint", "img_qwen_image_21")
                    and neg_prompt.strip()
                    and ((not call_params) or ("negative_prompt" in call_params))
                ):
                    kwargs["negative_prompt"] = neg_prompt.strip()

            if "callback_on_step_end" in call_params:
                def _step_cb(_pipe, step_idx, _timestep, cb_kwargs):
                    if cancel_event.is_set():
                        raise TaskCancelledError("采样被用户中止")
                    cur_step = min(total_steps, int(step_idx) + 1)
                    pct = 35 + int((cur_step / total_steps) * 60)
                    progress_cb(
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

        progress_cb(phase="sampling", step=0, total_steps=total_steps, percent=35, detail=f"权重已就绪，开始 GPU 采样（0/{total_steps} 步）...")
        try:
            image = _run(width, height)
        except torch.cuda.OutOfMemoryError:
            self._log("⚠️ CUDA OOM：清空显存并启用注意力切分后重试")
            gc.collect()
            torch.cuda.empty_cache()
            if hasattr(pipe, "enable_attention_slicing"):
                try:
                    pipe.enable_attention_slicing("max")
                except Exception:
                    pass
            try:
                image = _run(width, height)
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                width, height = max(256, width // 2), max(256, height // 2)
                image = _run(width, height)

        progress_cb(phase="saving", percent=97, detail="正在保存高清成品图片...")
        out_path = os.path.join(output_dir, _timestamp_name(spec.server_key, "png"))
        image.save(out_path)
        elapsed = time.time() - t0
        return TaskExecutionResult(
            output_path=out_path,
            seed=use_seed,
            log=f"✅ 生图完成！耗时 {elapsed:.1f} 秒｜分辨率 {width}×{height}｜Seed: {use_seed}\n保存路径：{out_path}",
            extra={"width": width, "height": height},
        )

    # ------------------------------------------------------------------
    # Video Generation
    # ------------------------------------------------------------------
    def _load_video_pipeline(self, spec: VideoModelSpec) -> Any:
        try:
            return self._load_video_pipeline_inner(spec, force_download=False)
        except Exception as e:
            if _is_corrupt_safetensors_err(e):
                _purge_hf_repo_cache(spec.repo)
                return self._load_video_pipeline_inner(spec, force_download=True)
            raise

    def _load_video_pipeline_inner(self, spec: VideoModelSpec, force_download: bool = False) -> Any:
        torch = self._get_torch()
        key = spec.server_key
        repo = spec.repo

        if self._use_full_bf16():
            if key == "vid_wan21_1_3b":
                from diffusers import AutoencoderKLWan, WanPipeline

                vae = AutoencoderKLWan.from_pretrained(repo, subfolder="vae", torch_dtype=torch.float32, low_cpu_mem_usage=True, force_download=force_download)
                pipe = WanPipeline.from_pretrained(repo, vae=vae, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, force_download=force_download)
                if self._is_high_vram():
                    pipe.to("cuda")
                else:
                    if hasattr(pipe.vae, "enable_tiling"):
                        pipe.vae.enable_tiling()
                    pipe.enable_model_cpu_offload()
                return pipe

            from diffusers import LTXImageToVideoPipeline, LTXPipeline

            pipe_cls = LTXImageToVideoPipeline if key == "vid_ltx_i2v" else LTXPipeline
            pipe = pipe_cls.from_pretrained(repo, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, force_download=force_download)
            if self._is_high_vram():
                pipe.to("cuda")
            else:
                if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
                    pipe.vae.enable_tiling()
                pipe.enable_model_cpu_offload()
            return pipe

        from transformers import BitsAndBytesConfig

        bnb_4bit = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        if key == "vid_wan21_1_3b":
            from diffusers import AutoencoderKLWan, WanPipeline
            from transformers import UMT5EncoderModel

            te = UMT5EncoderModel.from_pretrained(repo, subfolder="text_encoder", quantization_config=bnb_4bit, torch_dtype=torch.float16, low_cpu_mem_usage=True, force_download=force_download)
            vae = AutoencoderKLWan.from_pretrained(repo, subfolder="vae", torch_dtype=torch.float32, low_cpu_mem_usage=True, force_download=force_download)
            pipe = WanPipeline.from_pretrained(repo, text_encoder=te, vae=vae, torch_dtype=torch.float16, low_cpu_mem_usage=True, force_download=force_download)
            if hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()
            pipe.enable_model_cpu_offload()
            return pipe

        from diffusers import LTXImageToVideoPipeline, LTXPipeline
        from transformers import T5EncoderModel

        te = T5EncoderModel.from_pretrained(repo, subfolder="text_encoder", quantization_config=bnb_4bit, torch_dtype=torch.float16, low_cpu_mem_usage=True, force_download=force_download)
        pipe_cls = LTXImageToVideoPipeline if key == "vid_ltx_i2v" else LTXPipeline
        pipe = pipe_cls.from_pretrained(repo, text_encoder=te, torch_dtype=torch.float16, low_cpu_mem_usage=True, force_download=force_download)
        if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()
        pipe.enable_model_cpu_offload()
        return pipe

    def generate_video(
        self,
        params: Dict[str, Any],
        output_dir: str,
        progress_cb: Callable[..., None],
        cancel_event: threading.Event,
    ) -> TaskExecutionResult:
        torch = self._get_torch()
        if torch is None or not torch.cuda.is_available():
            raise RuntimeError("未检测到 GPU！请在云端切换至 GPU / AMD ROCm 实例。")
        from diffusers.utils import export_to_video
        from PIL import Image

        spec: VideoModelSpec = params["model_spec"]
        step_align = 16 if spec.server_key == "vid_wan21_1_3b" else 32
        width = _align_dim(int(params["width"]), step_align)
        height = _align_dim(int(params["height"]), step_align)
        aligned_frames = _align_frames(int(params["num_frames"]), spec.server_key)
        total_steps = max(1, int(params["steps"]))
        fps = max(1, int(params["fps"]))
        use_seed = int(time.time() * 1000) % (2**31 - 1) if params.get("randomize_seed", True) else int(params.get("seed") or 42)
        t0 = time.time()

        progress_cb(phase="loading", model=spec.api_label, total_steps=total_steps, percent=8, detail=f"正在加载视频模型 {spec.api_label}...")
        with _watch_download_progress(spec.api_label, progress_cb):
            pipe = self.models.get_or_load(spec.server_key, lambda: self._load_video_pipeline(spec), slot="visual")
        if cancel_event.is_set():
            raise TaskCancelledError("视频任务已取消")

        progress_cb(phase="sampling", step=0, total_steps=total_steps, percent=30, detail=f"正在生成 {aligned_frames} 帧视频...")
        generator = torch.Generator(device="cpu").manual_seed(use_seed)
        kwargs: Dict[str, Any] = dict(
            prompt=params["prompt"],
            negative_prompt=(params.get("neg_prompt") or "").strip(),
            width=width,
            height=height,
            num_frames=aligned_frames,
            num_inference_steps=total_steps,
            guidance_scale=float(params["cfg_scale"]),
            generator=generator,
        )
        if spec.mode == "i2v":
            init_img = Image.open(params["init_image_path"]).convert("RGB").resize((width, height), Image.LANCZOS)
            kwargs["image"] = init_img

        try:
            call_params = set(inspect.signature(pipe.__call__).parameters.keys())
        except Exception:
            call_params = set()
        if "callback_on_step_end" in call_params:
            def _step_cb(_pipe, step_idx, _timestep, cb_kwargs):
                if cancel_event.is_set():
                    raise TaskCancelledError("视频采样被用户中止")
                cur = min(total_steps, int(step_idx) + 1)
                pct = 30 + int((cur / total_steps) * 65)
                progress_cb(phase="sampling", step=cur, total_steps=total_steps, percent=pct, detail=f"视频采样中：第 {cur}/{total_steps} 步 ({pct}%)")
                return cb_kwargs

            kwargs["callback_on_step_end"] = _step_cb

        with torch.inference_mode():
            frames = pipe(**kwargs).frames[0]

        progress_cb(phase="saving", percent=96, detail="正在封装 MP4 视频文件...")
        out_path = os.path.join(output_dir, _timestamp_name(spec.server_key, "mp4"))
        export_to_video(frames, out_path, fps=fps)
        elapsed = time.time() - t0
        dur = aligned_frames / fps
        return TaskExecutionResult(
            output_path=out_path,
            seed=use_seed,
            log=f"✅ 视频生成完成！耗时 {elapsed:.1f} 秒｜{width}×{height} · {aligned_frames}帧 ({dur:.1f}秒 @ {fps}fps)｜Seed: {use_seed}\n保存路径：{out_path}",
            extra={"width": width, "height": height, "frames": aligned_frames, "fps": fps},
        )

    # ------------------------------------------------------------------
    # Audio Engines (Edge-TTS, F5-TTS, GPT-SoVITS, IndexTTS-2, CosyVoice 2)
    # ------------------------------------------------------------------
    def generate_audio(
        self,
        engine: str,
        params: Dict[str, Any],
        output_dir: str,
        progress_cb: Callable[..., None],
        cancel_event: threading.Event,
    ) -> TaskExecutionResult:
        if cancel_event.is_set():
            raise TaskCancelledError("语音任务已取消")
        if engine == "edge":
            return self._run_edge_tts(params, output_dir, progress_cb)
        if engine == "f5":
            return self._run_f5_tts(params, output_dir, progress_cb)
        if engine == "gpt_sovits":
            return self._run_gpt_sovits(params, output_dir, progress_cb)
        if engine == "indextts2":
            return self._run_indextts2(params, output_dir, progress_cb)
        if engine == "cosyvoice2":
            return self._run_cosyvoice2(params, output_dir, progress_cb)
        raise ValueError(f"未知语音引擎: {engine}")

    def _run_edge_tts(self, params: Dict[str, Any], output_dir: str, progress_cb: Callable[..., None]) -> TaskExecutionResult:
        import edge_tts

        text = str(params.get("text") or "").strip()
        if not text:
            raise ValueError("配音文案不能为空")
        voice_label = str(params.get("voice") or "")
        voice_id = EDGE_VOICES.get(voice_label, voice_label if "-" in voice_label else "zh-CN-XiaoxiaoNeural")
        rate_pct = int(params.get("rate_pct") or 0)
        pitch_hz = int(params.get("pitch_hz") or 0)
        rate_str = f"{rate_pct:+d}%"
        pitch_str = f"{pitch_hz:+d}Hz"
        out_path = os.path.join(output_dir, _timestamp_name("edge_tts", "mp3"))
        t0 = time.time()
        progress_cb(phase="sampling", percent=45, detail="正在通过 Edge-TTS 生成神经主播语音...")

        async def _synth():
            comm = edge_tts.Communicate(text, voice=voice_id, rate=rate_str, pitch=pitch_str)
            await comm.save(out_path)

        try:
            asyncio.run(_synth())
        except RuntimeError:
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(_synth())
            finally:
                loop.close()
        elapsed = time.time() - t0
        return TaskExecutionResult(output_path=out_path, log=f"✅ Edge-TTS 配音完成！耗时 {elapsed:.1f} 秒\n保存路径：{out_path}")

    def _run_f5_tts(self, params: Dict[str, Any], output_dir: str, progress_cb: Callable[..., None]) -> TaskExecutionResult:
        ref_audio = params["ref_audio_path"]
        gen_text = str(params.get("gen_text") or "").strip()
        if not gen_text:
            raise ValueError("合成台词不能为空")
        use_seed = int(time.time() * 1000) % (2**31 - 1) if params.get("randomize_seed", True) else int(params.get("seed") or 42)
        out_path = os.path.join(output_dir, _timestamp_name("f5_clone", "wav"))
        t0 = time.time()
        progress_cb(phase="loading", percent=25, detail="正在加载 F5-TTS 声音克隆模型...")

        def _load():
            from f5_tts.api import F5TTS

            return F5TTS(device=self._audio_device())

        f5 = self.models.get_or_load("aud_f5_tts", _load, slot="audio")
        progress_cb(phase="sampling", percent=60, detail="正在使用 F5-TTS 合成克隆语音...")
        infer_kwargs = dict(
            ref_file=ref_audio,
            ref_text=str(params.get("ref_text") or "").strip(),
            gen_text=gen_text,
            file_wave=out_path,
            speed=float(params.get("speed") or 1.0),
            remove_silence=bool(params.get("remove_silence", False)),
            seed=use_seed,
        )
        sig = inspect.signature(f5.infer)
        f5.infer(**{k: v for k, v in infer_kwargs.items() if k in sig.parameters})
        elapsed = time.time() - t0
        return TaskExecutionResult(output_path=out_path, seed=use_seed, log=f"✅ F5-TTS 声音克隆完成！耗时 {elapsed:.1f} 秒｜Seed: {use_seed}\n保存路径：{out_path}")

    def _run_gpt_sovits(self, params: Dict[str, Any], output_dir: str, progress_cb: Callable[..., None]) -> TaskExecutionResult:
        ref_audio = params["ref_audio_path"]
        gen_text = str(params.get("gen_text") or "").strip()
        if not gen_text:
            raise ValueError("合成台词不能为空")
        gsv_dir = os.path.join(self.env["base_dir"], "GPT-SoVITS")
        out_path = os.path.join(output_dir, _timestamp_name("gpt_sovits", "wav"))
        t0 = time.time()
        progress_cb(phase="loading", percent=25, detail="正在准备 GPT-SoVITS 本地推理服务...")

        def _ensure():
            from huggingface_hub import snapshot_download

            if not os.path.isdir(os.path.join(gsv_dir, "GPT_SoVITS")):
                subprocess.run(["git", "clone", "--depth", "1", "https://github.com/RVC-Boss/GPT-SoVITS.git", gsv_dir], check=True)
            pre_dir = os.path.join(gsv_dir, "GPT_SoVITS", "pretrained_models")
            marker = os.path.join(pre_dir, ".t4_ready")
            if not os.path.exists(marker):
                os.makedirs(pre_dir, exist_ok=True)
                snapshot_download(
                    repo_id="lj1095/GPT-SoVITS",
                    local_dir=pre_dir,
                    allow_patterns=["*.pth", "*.ckpt", "*.bin", "*.json", "*.txt", "*.yaml", "chinese-*/*", "gsv-v2final-pretrained/*"],
                )
                open(marker, "w").write("ok")
            subprocess.run(["pkill", "-f", "api_v2.py"], check=False)
            time.sleep(0.5)
            proc = subprocess.Popen(
                [sys.executable, "api_v2.py", "-a", "127.0.0.1", "-p", "9880", "-c", "GPT_SoVITS/configs/tts_infer.yaml"],
                cwd=gsv_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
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
            raise RuntimeError("GPT-SoVITS 启动超时（120秒）")

        self.models.get_or_load("aud_gpt_sovits", _ensure, slot="audio")
        progress_cb(phase="sampling", percent=65, detail="正在使用 GPT-SoVITS 合成声音...")
        body = json.dumps(
            {
                "text": gen_text,
                "text_lang": str(params.get("text_lang") or "zh"),
                "ref_audio_path": ref_audio,
                "prompt_text": str(params.get("prompt_text") or "").strip(),
                "prompt_lang": str(params.get("prompt_lang") or "zh"),
                "speed_factor": float(params.get("speed_factor") or 1.0),
                "text_split_method": "cut5",
                "media_type": "wav",
            }
        ).encode("utf-8")
        req = urllib.request.Request("http://127.0.0.1:9880/tts", data=body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=180) as resp:
            with open(out_path, "wb") as f:
                f.write(resp.read())
        elapsed = time.time() - t0
        return TaskExecutionResult(output_path=out_path, log=f"✅ GPT-SoVITS 合成完成！耗时 {elapsed:.1f} 秒\n保存路径：{out_path}")

    def _run_indextts2(self, params: Dict[str, Any], output_dir: str, progress_cb: Callable[..., None]) -> TaskExecutionResult:
        ref_audio = params["ref_audio_path"]
        gen_text = str(params.get("gen_text") or "").strip()
        if not gen_text:
            raise ValueError("合成台词不能为空")
        idx_dir = os.path.join(self.env["base_dir"], "index-tts")
        out_path = os.path.join(output_dir, _timestamp_name("indextts2", "wav"))
        t0 = time.time()
        progress_cb(phase="loading", percent=25, detail="正在按需加载 IndexTTS-2...")

        def _load():
            from huggingface_hub import snapshot_download

            if not os.path.isdir(os.path.join(idx_dir, "indextts")):
                subprocess.run(["git", "clone", "--depth", "1", "https://github.com/index-tts/index-tts.git", idx_dir], check=True)
            ckpt_dir = os.path.join(idx_dir, "checkpoints")
            marker = os.path.join(ckpt_dir, ".t4_ready")
            if not os.path.exists(marker):
                os.makedirs(ckpt_dir, exist_ok=True)
                snapshot_download(repo_id="IndexTeam/IndexTTS-2", local_dir=ckpt_dir)
                open(marker, "w").write("ok")
            if idx_dir not in sys.path:
                sys.path.insert(0, idx_dir)
            tts_cls = None
            for m, c in (("indextts.infer_v2", "IndexTTS2"), ("indextts.infer_v2_5", "IndexTTS2"), ("indextts.infer", "IndexTTS")):
                try:
                    tts_cls = getattr(__import__(m, fromlist=[c]), c)
                    break
                except Exception:
                    continue
            if tts_cls is None:
                raise ImportError("无法导入 IndexTTS2 推理类")
            kw = dict(cfg_path=os.path.join(ckpt_dir, "config.yaml"), model_dir=ckpt_dir, use_fp16=True, device=self._audio_device())
            sig = inspect.signature(tts_cls.__init__)
            return tts_cls(**{k: v for k, v in kw.items() if k in sig.parameters})

        tts = self.models.get_or_load("aud_indextts2", _load, slot="audio")
        progress_cb(phase="sampling", percent=65, detail="正在使用 IndexTTS-2 合成高自然度语音...")
        infer_kw: Dict[str, Any] = dict(spk_audio_prompt=ref_audio, audio_prompt=ref_audio, text=gen_text, output_path=out_path)
        emo = str(params.get("emo_text") or "").strip()
        if emo:
            infer_kw["use_emo_text"] = True
            infer_kw["emo_text"] = emo
        sig = inspect.signature(tts.infer)
        tts.infer(**{k: v for k, v in infer_kw.items() if k in sig.parameters})
        elapsed = time.time() - t0
        return TaskExecutionResult(output_path=out_path, log=f"✅ IndexTTS-2 合成完成！耗时 {elapsed:.1f} 秒\n保存路径：{out_path}")

    def _run_cosyvoice2(self, params: Dict[str, Any], output_dir: str, progress_cb: Callable[..., None]) -> TaskExecutionResult:
        torch = self._get_torch()
        import torchaudio

        ref_audio = params["ref_audio_path"]
        gen_text = str(params.get("gen_text") or "").strip()
        if not gen_text:
            raise ValueError("合成台词不能为空")
        cv_dir = os.path.join(self.env["base_dir"], "CosyVoice")
        out_path = os.path.join(output_dir, _timestamp_name("cosyvoice2", "wav"))
        t0 = time.time()
        progress_cb(phase="loading", percent=25, detail="正在按需加载 CosyVoice 2-0.5B...")

        def _load():
            from huggingface_hub import snapshot_download

            if not os.path.isdir(os.path.join(cv_dir, "cosyvoice")):
                subprocess.run(["git", "clone", "--recursive", "--depth", "1", "https://github.com/FunAudioLLM/CosyVoice.git", cv_dir], check=True)
            model_dir = os.path.join(cv_dir, "pretrained_models", "CosyVoice2-0.5B")
            marker = os.path.join(model_dir, ".t4_ready")
            if not os.path.exists(marker):
                os.makedirs(model_dir, exist_ok=True)
                snapshot_download(repo_id="FunAudioLLM/CosyVoice2-0.5B", local_dir=model_dir)
                open(marker, "w").write("ok")
            for p in (os.path.join(cv_dir, "third_party", "Matcha-TTS"), cv_dir):
                if p not in sys.path:
                    sys.path.insert(0, p)
            try:
                from cosyvoice.cli.cosyvoice import CosyVoice2 as cls
            except Exception:
                from cosyvoice.cli.cosyvoice import AutoModel as cls
            kw = dict(model_dir=model_dir, fp16=True)
            sig = inspect.signature(cls.__init__)
            return cls(**{k: v for k, v in kw.items() if k in sig.parameters})

        cv = self.models.get_or_load("aud_cosyvoice2", _load, slot="audio")
        from cosyvoice.utils.file_utils import load_wav

        progress_cb(phase="sampling", percent=65, detail="正在使用 CosyVoice 2 合成语音...")
        prompt_speech_16k = load_wav(ref_audio, 16000)
        instruct = str(params.get("instruct_text") or "").strip()
        speed = float(params.get("speed") or 1.0)
        if instruct and hasattr(cv, "inference_instruct2"):
            gen = cv.inference_instruct2(gen_text, instruct, prompt_speech_16k, stream=False, speed=speed)
        else:
            gen = cv.inference_zero_shot(gen_text, str(params.get("prompt_text") or "").strip(), prompt_speech_16k, stream=False, speed=speed)
        chunks = [item["tts_speech"] for item in gen]
        if not chunks:
            raise RuntimeError("CosyVoice 2 未返回音频张量")
        full_audio = torch.cat(chunks, dim=1)
        torchaudio.save(out_path, full_audio, getattr(cv, "sample_rate", 24000))
        elapsed = time.time() - t0
        return TaskExecutionResult(output_path=out_path, log=f"✅ CosyVoice 2 合成完成！耗时 {elapsed:.1f} 秒\n保存路径：{out_path}")

    # ------------------------------------------------------------------
    # FFmpeg Audio-Video Mux
    # ------------------------------------------------------------------
    def mux_av(
        self,
        params: Dict[str, Any],
        output_dir: str,
        progress_cb: Callable[..., None],
        cancel_event: threading.Event,
    ) -> TaskExecutionResult:
        if cancel_event.is_set():
            raise TaskCancelledError("音视频合成任务已取消")
        video_path = params["video_path"]
        voice_path = params.get("voice_path")
        bgm_path = params.get("bgm_path")
        voice_vol = float(params.get("voice_vol", 1.0))
        bgm_vol = float(params.get("bgm_vol", 0.25))
        loop_video = bool(params.get("loop_video_to_audio", True))

        progress_cb(phase="sampling", percent=45, detail="正在使用 FFmpeg 合成有声 MP4...")
        out_path = os.path.join(output_dir, _timestamp_name("final_av", "mp4"))
        cmd = [_ffmpeg_bin(), "-y"]
        if loop_video:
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
            fc = f"[{voice_idx}:a]volume={voice_vol:.2f}[a1];[{bgm_idx}:a]volume={bgm_vol:.2f}[a2];[a1][a2]amix=inputs=2:duration=first:dropout_transition=2[aout]"
            cmd += ["-filter_complex", fc, "-map", "0:v:0", "-map", "[aout]"]
        elif voice_idx is not None:
            cmd += ["-filter_complex", f"[{voice_idx}:a]volume={voice_vol:.2f}[aout]", "-map", "0:v:0", "-map", "[aout]"]
        else:
            cmd += ["-filter_complex", f"[{bgm_idx}:a]volume={bgm_vol:.2f}[aout]", "-map", "0:v:0", "-map", "[aout]"]

        cmd += ["-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", out_path]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg 合成失败：\n{res.stderr[-600:]}")
        return TaskExecutionResult(output_path=out_path, log=f"✅ 有声视频合成成功！\n保存路径：{out_path}")
