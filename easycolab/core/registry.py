"""Single source of truth for models, presets, ratios, audio engines, and cloud nodes.

Zero third-party dependencies so both local desktop/MCP and cloud server share the exact
same catalog without drift.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class ImageModelSpec:
    id: str
    server_key: str
    api_label: str
    repo: str
    steps: int
    cfg: float
    desc: str
    chinese: bool = False
    full_bf16_repo: str = ""
    notes: str = ""

    def to_dict(self) -> Dict[str, object]:
        return {
            "id": self.id,
            "alias": self.id,
            "key": self.server_key,
            "label": self.api_label,
            "repo": self.repo,
            "steps": self.steps,
            "cfg": self.cfg,
            "chinese": self.chinese,
            "desc": self.desc,
            "notes": self.notes or self.desc,
        }


@dataclass(frozen=True)
class VideoModelSpec:
    id: str
    server_key: str
    api_label: str
    repo: str
    mode: str  # "t2v" or "i2v"
    fps: int
    steps: int
    cfg: float
    desc: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "id": self.id,
            "key": self.server_key,
            "label": self.api_label,
            "repo": self.repo,
            "mode": self.mode,
            "fps": self.fps,
            "steps": self.steps,
            "cfg": self.cfg,
            "desc": self.desc,
        }


@dataclass(frozen=True)
class AudioEngineSpec:
    id: str
    name: str
    output_ext: str
    needs_ref_audio: bool
    desc: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "id": self.id,
            "name": self.name,
            "output_ext": self.output_ext,
            "needs_ref_audio": self.needs_ref_audio,
            "desc": self.desc,
        }


@dataclass(frozen=True)
class NodeProfile:
    id: str
    combo_label: str
    display_name: str
    console_url: str
    img_ids: Tuple[str, ...]
    vid_ids: Tuple[str, ...]
    aud_ids: Tuple[str, ...]
    img_hint: str
    vid_hint: str
    aud_hint: str
    img_labels: Dict[str, str] = field(default_factory=dict)
    vid_labels: Dict[str, str] = field(default_factory=dict)


# ==============================================================================
# Image Models
# ==============================================================================
IMAGE_MODEL_LIST: Tuple[ImageModelSpec, ...] = (
    ImageModelSpec(
        id="flux2_klein",
        server_key="img_flux2_klein",
        api_label="FLUX.2 Klein 4B (Apache-2.0 · 中英文极速旗舰 · 4步)",
        repo="black-forest-labs/FLUX.2-klein-4B",
        steps=4,
        cfg=1.0,
        chinese=True,
        desc="Black Forest Labs 新一代开源 Apache-2.0 极速旗舰（免鉴权），原生理解中英文，仅需 4 步即可出商业级光影质感（约 6~10 秒/张）。",
        notes="首选高速商业质感模型，4 步出图约 6~10 秒，免鉴权",
    ),
    ImageModelSpec(
        id="qwen_image_21",
        server_key="img_qwen_image_21",
        api_label="Qwen-Image 2.1 Turbo (7B DiT · 中文海报/排版王者 · 8步)",
        repo="Qwen/Qwen-Image-2.1-Turbo",
        steps=8,
        cfg=1.0,
        chinese=True,
        desc="通义 7B DiT + Qwen3-VL-8B 极速版（免鉴权），8 步直出高精度中英文排版与国风海报（约 30GB 权重，推荐 48G/192G 节点）。",
        notes="中文海报/中英排版/新中式美学首选（需 48G/192G 节点）",
    ),
    ImageModelSpec(
        id="sana_sprint",
        server_key="img_sana_sprint",
        api_label="SANA-Sprint 1.6B (Apache-2.0 · 2步4秒超快草图)",
        repo="Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers",
        steps=2,
        cfg=4.5,
        chinese=False,
        desc="NVIDIA 1.6B 线性 DiT 极速架构（Apache-2.0 免鉴权），2 步约 4 秒生成 1024px 高清图，适合快速抽卡与构图探索。",
        notes="2 步约 4 秒超快灵感探索",
    ),
    ImageModelSpec(
        id="realvisxl",
        server_key="img_realvisxl",
        api_label="RealVisXL V5.0 Lightning (写实摄影极速 · 6步 · T4推荐)",
        repo="SG161222/RealVisXL_V5.0_Lightning",
        steps=6,
        cfg=1.8,
        chinese=False,
        desc="经典 SDXL 写实人像/产品/摄影模型，原生 FP16 跑满 T4 硬件加速，6 步极速出图（约 5~10 秒/张），英文提示词效果最佳。",
        notes="经典 SDXL 写实人像/产品摄影",
    ),
    ImageModelSpec(
        id="animagine4",
        server_key="img_animagine4",
        api_label="Animagine XL 4.0 (二次元/日漫插画 · 25步)",
        repo="cagliostrolab/animagine-xl-4.0",
        steps=25,
        cfg=5.5,
        chinese=False,
        desc="开源二次元动漫旗舰模型，原生 FP16 稳跑 T4，适合高质量动漫角色、海报与插画（推荐英文标签风格提示词）。",
        notes="二次元/日漫插画旗舰",
    ),
    ImageModelSpec(
        id="z_image_turbo",
        server_key="img_z_image_turbo",
        api_label="Z-Image-Turbo (4-bit · 中英文/海报极强 · 9步 · 较慢)",
        repo="Disty0/Z-Image-Turbo-SDNQ-uint4-svd-r32",
        full_bf16_repo="Tongyi-MAI/Z-Image-Turbo",
        steps=9,
        cfg=0.0,
        chinese=True,
        desc="阿里通义 Z-Image-Turbo 4-bit 量化版，原生理解中文并支持文字直出；大显存/ROCm 自动切官方满血 BF16。",
        notes="中英文海报直出文字（大显存节点自动走满血 BF16）",
    ),
    ImageModelSpec(
        id="flux_schnell",
        server_key="img_flux_schnell",
        api_label="FLUX.1-schnell (4-bit NF4 · 开源旗舰极速 · 4步)",
        repo="black-forest-labs/FLUX.1-schnell",
        steps=4,
        cfg=0.0,
        chinese=False,
        desc="Black Forest Labs 开源生图旗舰极速版（免鉴权），4-bit NF4 量化适配 T4，仅需 4 步即可输出极高光影质感与准确英文排版。",
        notes="FLUX.1 4 步极速版",
    ),
    ImageModelSpec(
        id="flux_dev",
        server_key="img_flux_dev",
        api_label="FLUX.1-dev (4-bit NF4 · 顶级画质 · 24步 · 需HF Token)",
        repo="black-forest-labs/FLUX.1-dev",
        steps=24,
        cfg=3.5,
        chinese=False,
        desc="FLUX 顶级精雕版（4-bit NF4）。注意：HuggingFace 官方仓库需申请协议并配置 HF_TOKEN；若无 Token 请直接使用免鉴权的 FLUX.1-schnell。",
        notes="FLUX 顶级精雕版（需 HF Token）",
    ),
    ImageModelSpec(
        id="juggernaut_x",
        server_key="img_juggernaut_x",
        api_label="Juggernaut X v10 (电影级写实大片 · 28步)",
        repo="RunDiffusion/Juggernaut-X-v10",
        steps=28,
        cfg=5.0,
        chinese=False,
        desc="RunDiffusion 电影感写实大模型，原生 FP16 常驻 T4 显存跑满速度，擅长细腻皮肤纹理、胶片光影与建筑空间。",
        notes="电影感写实大片",
    ),
    ImageModelSpec(
        id="kolors",
        server_key="img_kolors",
        api_label="Kolors 可图 (FP16 · 原生中文/国潮写实 · 25步)",
        repo="Kwai-Kolors/Kolors-diffusers",
        steps=25,
        cfg=5.0,
        chinese=True,
        desc="快手开源可图大模型（原生 FP16 + 显存卸载），原生深度理解中文长提示词与古风国潮审美，T4 硬件加速顺畅。",
        notes="国潮与古风中文写实",
    ),
)

IMAGE_MODELS: Dict[str, ImageModelSpec] = {m.id: m for m in IMAGE_MODEL_LIST}
IMAGE_MODELS_BY_LABEL: Dict[str, ImageModelSpec] = {m.api_label: m for m in IMAGE_MODEL_LIST}
IMAGE_MODELS_BY_KEY: Dict[str, ImageModelSpec] = {m.server_key: m for m in IMAGE_MODEL_LIST}

IMAGE_RATIOS: Dict[str, Tuple[int, int]] = {
    "3:4 竖版海报 (768 × 1024)": (768, 1024),
    "1:1 方形 (1024 × 1024)": (1024, 1024),
    "16:9 横屏 (1024 × 576)": (1024, 576),
    "9:16 竖屏壁纸/短视频 (576 × 1024)": (576, 1024),
    "4:3 横版配图 (1024 × 768)": (1024, 768),
    "快速预览 (768 × 768)": (768, 768),
}

RATIO_ALIASES: Dict[str, str] = {
    "1:1": "1:1 方形 (1024 × 1024)",
    "16:9": "16:9 横屏 (1024 × 576)",
    "9:16": "9:16 竖屏壁纸/短视频 (576 × 1024)",
    "3:4": "3:4 竖版海报 (768 × 1024)",
    "4:3": "4:3 横版配图 (1024 × 768)",
    "768": "快速预览 (768 × 768)",
    "preview": "快速预览 (768 × 768)",
}

IMAGE_PRESETS: List[Dict[str, str]] = [
    {
        "model_id": "flux2_klein",
        "button": "模板: FLUX.2极速",
        "prompt": "极简京都秋日旅行海报，清晨薄雾中的朱红鸟居与石板路，落叶飘散在暖金色晨光里，商业摄影级光影与细腻材质，85mm 浅景深",
        "neg": "",
        "ratio": "3:4 竖版海报 (768 × 1024)",
    },
    {
        "model_id": "qwen_image_21",
        "button": "模板: Qwen2.1海报",
        "prompt": "新中式植物志展陈海报，深绿釉色陶瓷花瓶插着几枝带露水的白色玉兰花，柔和自然侧光，顶部精致宋体大字「春山玉兰」，底部小字「2026 东方美学特展」，构图高级克制",
        "neg": "",
        "ratio": "3:4 竖版海报 (768 × 1024)",
    },
    {
        "model_id": "z_image_turbo",
        "button": "模板: 汉服中文海报",
        "prompt": "电影级写实摄影，一位身穿红色刺绣汉服的中国年轻女子站在西安大雁塔夜景前，手持折扇，灯笼暖光映照面部，海报顶部有精致金色书法字「长安夜」，超高清细节",
        "neg": "",
        "ratio": "3:4 竖版海报 (768 × 1024)",
    },
    {
        "model_id": "realvisxl",
        "button": "模板: 写实电影人像",
        "prompt": "Cinematic editorial portrait photography of a young woman in a cozy rainy Tokyo cafe at night, warm tungsten bokeh lights, 85mm lens, f/1.4, natural skin texture",
        "neg": "low quality, blurry, deformed, cartoon, watermark",
        "ratio": "9:16 竖屏壁纸/短视频 (576 × 1024)",
    },
    {
        "model_id": "animagine4",
        "button": "模板: 赛博二次元",
        "prompt": "masterpiece, best quality, 1girl, silver hair, cyberpunk jacket, standing on neon rooftop overlooking rainy city at night, glowing holograms",
        "neg": "lowres, bad anatomy, bad hands, worst quality, blurry",
        "ratio": "16:9 横屏 (1024 × 576)",
    },
    {
        "model_id": "kolors",
        "button": "模板: Kolors国潮",
        "prompt": "国潮电影级写实人像，江南水乡清晨薄雾中的古风少女撑油纸伞走过青石板桥，柔美晨光穿透柳枝，皮肤质感真实细腻，85mm大光圈浅景深",
        "neg": "模糊，低画质，畸形手指，水印",
        "ratio": "3:4 竖版海报 (768 × 1024)",
    },
]

# ==============================================================================
# Video Models
# ==============================================================================
VIDEO_MODEL_LIST: Tuple[VideoModelSpec, ...] = (
    VideoModelSpec(
        id="wan21",
        server_key="vid_wan21_1_3b",
        api_label="Wan2.1-T2V-1.3B (阿里万相 · 中/英文文生视频)",
        repo="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        mode="t2v",
        fps=16,
        steps=28,
        cfg=5.0,
        desc="阿里万相开源 1.3B 文生视频模型，原生支持中文与英文提示词，T4 下自动启用 4-bit 文本编码器 + 显存分块卸载防崩溃。",
    ),
    VideoModelSpec(
        id="ltx_t2v",
        server_key="vid_ltx_t2v",
        api_label="LTX-Video 2B (文生视频 · 快速出片)",
        repo="Lightricks/LTX-Video",
        mode="t2v",
        fps=24,
        steps=28,
        cfg=3.0,
        desc="Lightricks 2B 极速 DiT 视频模型（推荐英文提示词），适合快速测试分镜与动态效果。",
    ),
    VideoModelSpec(
        id="ltx_i2v",
        server_key="vid_ltx_i2v",
        api_label="LTX-Video 2B (首帧图生视频 · I2V)",
        repo="Lightricks/LTX-Video",
        mode="i2v",
        fps=24,
        steps=28,
        cfg=3.0,
        desc="上传首帧参考图，让静态画面按运镜提示词自然动起来。",
    ),
)

VIDEO_MODELS: Dict[str, VideoModelSpec] = {m.id: m for m in VIDEO_MODEL_LIST}
VIDEO_MODELS_BY_LABEL: Dict[str, VideoModelSpec] = {m.api_label: m for m in VIDEO_MODEL_LIST}
VIDEO_MODELS_BY_KEY: Dict[str, VideoModelSpec] = {m.server_key: m for m in VIDEO_MODEL_LIST}

VIDEO_RESOLUTIONS: Dict[str, Tuple[int, int]] = {
    "640 × 384 (16:9 省显存快速 · T4 推荐)": (640, 384),
    "832 × 480 (16:9 480P 标准高清)": (832, 480),
    "384 × 640 (9:16 竖屏短视频 · T4 推荐)": (384, 640),
    "480 × 832 (9:16 480P 竖屏高清)": (480, 832),
    "512 × 512 (1:1 方形)": (512, 512),
}

VIDEO_PRESETS: List[Dict[str, object]] = [
    {
        "model_id": "wan21",
        "button": "模板: 橘猫海滩(Wan中文)",
        "prompt": "一只可爱的橘猫戴着小太阳镜坐在海边沙滩椅上，海浪轻轻拍打沙滩，夕阳金光洒满海面，镜头缓慢推近，电影级质感，自然动态",
        "neg": "模糊，抖动，变形，低画质，水印，静止不动",
        "res": "640 × 384 (16:9 省显存快速 · T4 推荐)",
        "frames": 33,
    },
    {
        "model_id": "ltx_t2v",
        "button": "模板: 赛博夜景航拍(LTX)",
        "prompt": "A cinematic drone tracking shot gliding over a glowing cyberpunk neon street in the rain at night, reflections shimmering on wet asphalt, photorealistic",
        "neg": "worst quality, inconsistent motion, blurry, jittery, distorted, watermark",
        "res": "640 × 384 (16:9 省显存快速 · T4 推荐)",
        "frames": 49,
    },
]

# ==============================================================================
# Audio Engines & Edge-TTS Voices
# ==============================================================================
AUDIO_ENGINE_ORDER: Tuple[str, ...] = ("edge", "f5", "gpt_sovits", "indextts2", "cosyvoice2")

AUDIO_ENGINES: Dict[str, AudioEngineSpec] = {
    "edge": AudioEngineSpec("edge", "⚡ Edge-TTS 主播", ".mp3", False, "零显存微软神经语音主播配音"),
    "f5": AudioEngineSpec("f5", "🔥 F5-TTS 克隆", ".wav", True, "3~10 秒零样本中英文声音克隆"),
    "gpt_sovits": AudioEngineSpec("gpt_sovits", "🎭 GPT-SoVITS", ".wav", True, "高相似度跨语种声音克隆"),
    "indextts2": AudioEngineSpec("indextts2", "🎯 IndexTTS-2", ".wav", True, "高自然度长段旁白与情感控制"),
    "cosyvoice2": AudioEngineSpec("cosyvoice2", "🗣️ CosyVoice 2", ".wav", True, "情感/方言自然指令控制"),
}

EDGE_VOICES: Dict[str, str] = {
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

# ==============================================================================
# Cloud Node Profiles
# ==============================================================================
NODE_ORDER: Tuple[str, ...] = ("colab", "kaggle", "modelscope", "amd_radeon", "custom")

NODE_PROFILES: Dict[str, NodeProfile] = {
    "colab": NodeProfile(
        id="colab",
        combo_label="Google Colab (免费 T4 · 15GB)",
        display_name="Colab 免费 T4",
        console_url="https://colab.research.google.com/",
        img_ids=("flux2_klein", "sana_sprint", "realvisxl", "animagine4", "z_image_turbo", "flux_schnell", "flux_dev", "juggernaut_x"),
        vid_ids=("wan21", "ltx_t2v", "ltx_i2v"),
        aud_ids=("edge", "f5", "gpt_sovits", "indextts2"),
        img_hint="🟢 Colab T4 (15G显存/12.7G内存)：推荐优先用 FLUX.2 Klein 4B / SANA-Sprint / RealVisXL 极速出图（已隐藏超内存的 Kolors 与 Qwen-Image 2.1）",
        vid_hint="🟢 Colab T4：已开启 4-bit 文本编码器防爆内存，推荐优先使用 640×384 (33~49 帧)",
        aud_hint="🟢 Colab T4：支持 4 款稳跑语音引擎；已隐藏依赖 conda/pynini 的 CosyVoice 2",
    ),
    "kaggle": NodeProfile(
        id="kaggle",
        combo_label="Kaggle Notebook (双卡 T4×2 · 30GB)",
        display_name="Kaggle 双卡 T4×2",
        console_url="https://www.kaggle.com/code",
        img_ids=("flux2_klein", "sana_sprint", "realvisxl", "animagine4", "z_image_turbo", "flux_schnell", "flux_dev", "juggernaut_x", "kolors"),
        vid_ids=("wan21", "ltx_t2v", "ltx_i2v"),
        aud_ids=("edge", "f5", "gpt_sovits", "indextts2", "cosyvoice2"),
        img_hint="🟢 Kaggle 双卡 T4×2 (30G显存/31.3G内存)：FLUX.2 Klein 4B 双卡平衡约 6~10 秒出图，其余 8 款均可稳跑",
        vid_hint="🟢 Kaggle 双卡 T4×2：GPU0 负责视频生成，支持全部 3 款模型与 480P 高清",
        aud_hint="🟢 Kaggle 双卡 T4×2：全部 5 款语音引擎可用，克隆引擎自动隔离至 GPU1，与生图并行不抢显存",
    ),
    "modelscope": NodeProfile(
        id="modelscope",
        combo_label="魔搭 ModelScope (AMD 192G / NV 24G)",
        display_name="魔搭 ModelScope (AMD 192G / NV 24G)",
        console_url="https://www.modelscope.cn/my/mynotebook",
        img_ids=("flux2_klein", "qwen_image_21", "sana_sprint", "realvisxl", "animagine4", "z_image_turbo", "flux_schnell", "juggernaut_x", "kolors"),
        vid_ids=("wan21", "ltx_t2v", "ltx_i2v"),
        aud_ids=("edge",),
        img_labels={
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
        vid_labels={
            "wan21": "Wan2.1-T2V-1.3B (满血 BF16 · 中/英文文生视频)",
            "ltx_t2v": "LTX-Video 2B (满血 BF16 · 文生视频)",
            "ltx_i2v": "LTX-Video 2B (满血 BF16 · 首帧图生视频 I2V)",
        },
        img_hint="🔴 魔搭 ROCm / A10 (192G/24G)：自动适配满血 BF16 或 CPU offload，新增 FLUX.2 Klein 4B / Qwen-Image 2.1 / SANA-Sprint",
        vid_hint="🔴 魔搭：支持全系视频生成与 I2V（配合 Edge-TTS 与 FFmpeg 一键成片）",
        aud_hint="🔴 魔搭：已默认显示稳跑的 Edge-TTS；避免不兼容仓库拉取卡顿",
    ),
    "amd_radeon": NodeProfile(
        id="amd_radeon",
        combo_label="AMD Radeon Cloud (1 GPU · 16核 55GB · ROCm 7.2)",
        display_name="AMD Radeon Cloud (1 GPU · 16核 55GB · ROCm 7.2)",
        console_url="https://developer.amd.com.cn/radeon/",
        img_ids=("flux2_klein", "qwen_image_21", "sana_sprint", "realvisxl", "animagine4", "z_image_turbo", "flux_schnell", "juggernaut_x", "kolors"),
        vid_ids=("wan21", "ltx_t2v", "ltx_i2v"),
        aud_ids=("edge",),
        img_labels={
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
        vid_labels={
            "wan21": "Wan2.1-T2V-1.3B (满血 BF16 常驻 · 中/英文文生视频)",
            "ltx_t2v": "LTX-Video 2B (满血 BF16 常驻 · 文生视频)",
            "ltx_i2v": "LTX-Video 2B (满血 BF16 常驻 · 首帧图生视频 I2V)",
        },
        img_hint="🔴 AMD Radeon Cloud (W7900D 48G · 55G RAM · ROCm 7.2)：官方 rc-tunnel 直连 + 纯 HTTP/SSE v2 免 Gradio 极速启动",
        vid_hint="🔴 AMD Radeon Cloud (48G 显存)：Wan2.1-1.3B 与 LTX-Video 2B 全系满血 BF16 常驻高速出片",
        aud_hint="🔴 AMD Radeon Cloud (ROCm 7.2 · Py3.12)：已默认显示稳跑的 Edge-TTS",
    ),
    "custom": NodeProfile(
        id="custom",
        combo_label="自定义算力节点 (其他云 / 本地)",
        display_name="自定义算力节点",
        console_url="",
        img_ids=("flux2_klein", "qwen_image_21", "sana_sprint", "realvisxl", "animagine4", "z_image_turbo", "flux_schnell", "flux_dev", "juggernaut_x", "kolors"),
        vid_ids=("wan21", "ltx_t2v", "ltx_i2v"),
        aud_ids=("edge", "f5", "gpt_sovits", "indextts2", "cosyvoice2"),
        img_hint="🖥️ 自定义节点：已显示全部 10 款生图模型（精度与显存策略由远端硬件自动适配）",
        vid_hint="🖥️ 自定义节点：已显示全部 3 款视频模式",
        aud_hint="🖥️ 自定义节点：已显示全部 5 款语音引擎（需远端已安装对应依赖）",
    ),
}


# ==============================================================================
# Lookup Helpers
# ==============================================================================
def get_node_profile(node_id: Optional[str]) -> NodeProfile:
    key = (node_id or "colab").strip().lower()
    return NODE_PROFILES.get(key, NODE_PROFILES["custom"])


def resolve_image_model(query: Optional[str]) -> ImageModelSpec:
    raw = (query or "").strip()
    if not raw:
        return IMAGE_MODEL_LIST[0]
    low = raw.lower()
    if low in IMAGE_MODELS:
        return IMAGE_MODELS[low]
    if raw in IMAGE_MODELS_BY_LABEL:
        return IMAGE_MODELS_BY_LABEL[raw]
    if low in IMAGE_MODELS_BY_KEY:
        return IMAGE_MODELS_BY_KEY[low]
    for spec in IMAGE_MODEL_LIST:
        if low in spec.api_label.lower() or low in spec.repo.lower():
            return spec
    return IMAGE_MODEL_LIST[0]


def resolve_video_model(query: Optional[str]) -> VideoModelSpec:
    raw = (query or "").strip()
    if not raw:
        return VIDEO_MODEL_LIST[0]
    low = raw.lower()
    if low in VIDEO_MODELS:
        return VIDEO_MODELS[low]
    if raw in VIDEO_MODELS_BY_LABEL:
        return VIDEO_MODELS_BY_LABEL[raw]
    if low in VIDEO_MODELS_BY_KEY:
        return VIDEO_MODELS_BY_KEY[low]
    for spec in VIDEO_MODEL_LIST:
        if low in spec.api_label.lower() or low in spec.repo.lower():
            return spec
    return VIDEO_MODEL_LIST[0]


def resolve_ratio(query: Optional[str]) -> Tuple[str, Tuple[int, int]]:
    raw = (query or "").strip()
    if raw in IMAGE_RATIOS:
        return raw, IMAGE_RATIOS[raw]
    mapped = RATIO_ALIASES.get(raw.lower())
    if mapped and mapped in IMAGE_RATIOS:
        return mapped, IMAGE_RATIOS[mapped]
    default_label = "1:1 方形 (1024 × 1024)"
    return default_label, IMAGE_RATIOS[default_label]


def resolve_video_resolution(query: Optional[str]) -> Tuple[str, Tuple[int, int]]:
    raw = (query or "").strip()
    if raw in VIDEO_RESOLUTIONS:
        return raw, VIDEO_RESOLUTIONS[raw]
    for label, dims in VIDEO_RESOLUTIONS.items():
        if raw and raw.lower() in label.lower():
            return label, dims
    first = next(iter(VIDEO_RESOLUTIONS.keys()))
    return first, VIDEO_RESOLUTIONS[first]
