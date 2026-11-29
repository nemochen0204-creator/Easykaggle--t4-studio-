# ⚡ EasyKaggle-T4 Studio

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows_10%2F11-0078D6.svg)](../../releases)
[![GPU](https://img.shields.io/badge/Free_GPU-ModelScope_AMD_192G_%7C_AMD_Radeon_Cloud_%7C_Kaggle_T4x2_%7C_Colab_T4-76B900.svg)](#免费云端算力多平台对比)
[![Release](https://img.shields.io/badge/Download-Windows_.exe_v1.0.0-brightgreen.svg)](../../releases/latest)

**魔搭 AMD 192G · AMD Radeon Cloud (ROCm 7.2) · Kaggle 双卡 T4×2 · Google Colab 免费 T4 本地化多模态 AI 桌面工作台（Windows PySide6）**

> **English Summary**: EasyKaggle-T4 Studio is a Windows desktop workbench (`PySide6`) that turns free cloud GPUs—**ModelScope AMD 192GB (ROCm)**, **AMD Radeon Cloud (1 GPU · 16 vCPU · 55GB RAM · ROCm 7.2)**, **Kaggle dual Tesla T4×2 (30GB VRAM, 31GB RAM, 30 hrs/week)**, and **Google Colab free T4 (15GB VRAM)**—into a unified local-feeling studio for **AI image generation (7 models), AI video (T2V/I2V), voice cloning/TTS (5 engines), and FFmpeg A/V muxing**, with multi-GPU / high-VRAM slot isolation, automatic local media download, and a cloud-side idle auto-shutdown watchdog.

> 🙏 **开源致谢（Attribution）**：本项目的本地桌面端交互设计与「本地客户端 + 云端 GPU + 闲置休眠」架构理念，借鉴并二次改造自开源项目 **[`jayson-panganiban/easycolab`](https://github.com/jayson-panganiban/easycolab)**（Apache-2.0 协议）。原版面向 Google Colab 付费大显存实例（96GB G4 / H100 / A100）；本项目针对**零付费门槛的免费 T4 与 Kaggle 双卡 T4×2** 做了全面重构、多算力节点扩展与 OOM/排队避坑适配。

---

## 🏗️ 系统架构一览

```mermaid
flowchart LR
    subgraph Local["💻 Windows 本地桌面端 (EasyKaggle-T4 Studio · PySide6 / .exe)"]
        UI["生图 / 视频 / 语音克隆 / 一键合成 界面"]
        KB["kaggle_bridge.py\n(2s Quick Save + GPU 额度查询 + 信标监听)"]
        CB["t4_colab_bridge.py\n(Google OAuth 多账号归档与一键换号)"]
        OUT["自动回传成片\n%USERPROFILE%/Videos/EasyColab_T4"]
    end

    subgraph Cloud["☁️ Kaggle 免费双卡 T4×2 (30GB VRAM · 31.3GB RAM) / Colab T4"]
        G0["GPU0 (cuda:0) · 视觉槽位\n7 款生图 + Wan2.1 / LTX 视频"]
        G1["GPU1 (cuda:1) · 语音槽位\nEdge / F5 / GPT-SoVITS / IndexTTS-2 / CosyVoice 2"]
        WD["🛡️ 云端独立闲置看门狗\n(默认 30 分钟无任务自动卸载显存并停机)"]
        GR["Gradio 公网隧道 (*.gradio.live)"]
    end

    KB -->|"Quick Save 同步服务端 + 自动打开编辑页"| Cloud
    CB -->|"OAuth / 唤醒与释放"| Cloud
    GR -->|"JSON 信标 / ppng 自动回传链接"| UI
    UI <-->|"Gradio API 远程推理"| GR
    GR --> G0
    GR --> G1
    GR -->|"成品自动下载"| OUT
```

---

## ✨ 核心亮点

- **🔀 五算力节点一键切换 + 能力智能匹配**：
  - 切换节点时，桌面端会**自动隐藏该节点因内存、ROCm/Py3.12 依赖或鉴权限制无法稳定拉起的项目**，并动态切换真实精度提示（如 ROCm 满血 BF16 vs T4 4-bit）。
  - **魔搭 ModelScope（AMD 192G / NV 24G）**：`192GB` 显存 + `200GB` 内存，直接满血 BF16 常驻，配合 `hf-mirror` 与 `cloudflared` 隧道。
  - **AMD Radeon Cloud（1 GPU · W7900D 48G · 55GB 内存 · ROCm 7.2）**：自动调用平台官方 `rc-tunnel` 暴露 `https://rc-xxxx.radeon.firstdg.ai` 直连（绕开出网白名单限制），全系满血 BF16 常驻，自动隐藏门控与不兼容语音克隆仓库。
  - **Kaggle Notebook（免费双卡 T4×2）**：`2 × 14.6GB` 显存 + `~31.3GB` 内存 + 每周 `30` 小时免费额度，全部 7 生图 + 3 视频 + 5 语音全量开启。
  - **Google Colab（免费单卡 T4）**：`15GB` 显存 + `12.7GB` 内存，自动隐藏会爆 12.7G 内存的 `Kolors` 与不兼容的 `CosyVoice 2`。
  - **自定义算力节点**：支持填入任意自建或第三方运行 `easycolab_t4_app.py` 的 Gradio GPU 地址。
- **🚀 Kaggle 交互热池极速唤醒（避开批处理长队列）**：
  - 实测 Kaggle 免费批处理 GPU 队列常长期 `QUEUED`，而交互热池约 **25 秒**即可分配双卡 T4×2。
  - 桌面端通过 Kaggle API 2 秒 Quick Save 将最新服务端同步至独立 Notebook（**绝不覆盖你原有的 ComfyUI 等笔记本**），自动打开编辑页，点一次 **Run All** 后由云端信标自动回传公网链接并直连。
- **🧩 双卡槽位隔离（T4×2 专属）**：
  - 检测到双卡时，自动将**视觉模型固定在 `cuda:0`**、**语音模型固定在 `cuda:1`**，生图与配音可同时常驻显存、互不反复卸载。
- **🛡️ 云端双保险防烧额度**：
  - 除本地闲置倒计时外，云端服务端内置独立守护线程（默认 30 分钟无任务自动清显存并终止 Kaggle Jupyter 进程），即使电脑合盖关机或断网也不会空耗每周 30 小时额度。
- **📦 提供 Windows 绿色 `.exe`**：
  - 无需配置 Python 环境，下载解压即用；所有生成图片、视频、音频和合成 MP4 自动下载保存到本地目录并支持双击预览。

---

## 📊 免费云端算力多平台对比

| 对比项 | 魔搭 ModelScope (AMD 192G) | AMD Radeon Cloud (ROCm 7.2) | Kaggle Notebook (双卡 T4×2) | Google Colab (单卡 T4) |
| :--- | :--- | :--- | :--- | :--- |
| **GPU 显存** | **AMD 192 GB (ROCm)** / NV 24 GB | **Radeon PRO W7900D 48 GB (ROCm 7.2)** | `2 × Tesla T4`（约 **29.2 GB**） | `1 × Tesla T4`（约 **15 GB**） |
| **系统内存 (RAM)** | **200 GB** | **55 GB**（16 核 CPU） | **~31.3 GB** | **~12.7 GB** |
| **推理精度策略** | **满血原版 BF16 全常驻** | **满血 BF16 全常驻**（W7900D 48G ≥ 46G 阈值免 offload） | SDXL FP16 + FLUX/视频 4-bit | SDXL CUDA 直载 + FLUX/视频 4-bit |
| **额度与网络** | 免费 100h + `hf-mirror` + `cloudflared` | 开发者云积分 + `hf-mirror` + 官方 **`rc-tunnel`** | 每周 30h + `gradio.live` | 动态限额 + `gradio.live` |

---

## 🎨 内置多模态模型与引擎（全部按需云端懒加载）

| 类别 | 内置模型 / 引擎 | 特点说明 |
| :--- | :--- | :--- |
| **AI 生图（7 款）** | `RealVisXL V5.0 Lightning`、`Z-Image-Turbo (4-bit)`、`FLUX.1-schnell (4-bit NF4)`、`FLUX.1-dev (4-bit NF4 · 需 HF Token)`、`Animagine XL 4.0`、`Juggernaut X v10`、`Kolors 可图` | 覆盖 6 步写实极速出图（~5-10s）、原生中文/海报文字直出、开源旗舰 FLUX、二次元与国潮写实 |
| **AI 视频（3 模式）** | `Wan2.1-T2V-1.3B`（中英文文生视频）、`LTX-Video 2B`（文生视频 & 首帧图生视频 I2V） | 4-bit 文本编码器 + 分块卸载防爆内存；支持将刚生成的图片一键发往 I2V |
| **语音与克隆（5 引擎）** | `Edge-TTS`、`F5-TTS`、`GPT-SoVITS`、`IndexTTS-2`、`CosyVoice 2 (0.5B)` | 覆盖 0 显存主播配音、3~10 秒零样本声音克隆与自然语言情感/方言指令控制 |
| **一键后期** | `FFmpeg` 云端音视频合成 | 将无声 AI 视频 + 克隆人声 + BGM 一键合成有声 MP4 并回传本地 |

---

## 🚀 快速开始

### 方式一：直接下载 Windows 绿色版 `.exe`（推荐，免装 Python）

1. 前往本仓库右侧 **[Releases](../../releases/latest)** 页面，下载 **`EasyKaggle-T4-Studio-win64.zip`** 并解压到任意英文路径。
2. 双击运行 **`EasyKaggle-T4-Studio.exe`**。
3. **连接 Kaggle 双卡 T4×2（推荐）**：
   - 算力节点切到 **`Kaggle Notebook (双卡 T4×2 · 30GB)`**；
   - 点击 **「🔑 绑定 API Token」**，粘贴 Kaggle Settings 生成的 `KGAT_` Token 并填写你的 Kaggle 用户名（或直接导入传统 `kaggle.json`）；
   - 点击 **「🚀 一键同步并唤醒 Kaggle T4×2」** → 自动弹出 Kaggle 编辑页后确认右侧 **Session options → Internet 为开启** → 点顶部 **Run All** → 首次装依赖约 1~2 分钟后，本地桌面端自动获取链接并直连！
4. **连接 Google Colab 免费 T4**：
   - 算力节点切到 **`Google Colab (免费 T4 · 15GB)`**；
   - 可点击 **「绑定 / 换号」** 授权 Google 账号尝试免网页唤醒，或点击 **「📄 定位 Notebook」** 将 `EasyColab_T4_Server.ipynb` 上传到 Colab 网页运行，再粘贴生成的 `https://xxxx.gradio.live` 链接直连。

### 方式二：从源码运行 / 自行打包 `.exe`

```bash
git clone https://github.com/nemochen0204-creator/Easykaggle--t4-studio-.git
cd Easykaggle--t4-studio-

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 启动本地桌面工作台
python easycolab_t4_desktop.py

# （可选）自行编译 Windows .exe 与绿色分发 zip
pip install pyinstaller
python build_exe.py
```

---

## 📁 项目文件说明

| 文件 | 作用 |
| :--- | :--- |
| `easycolab_t4_desktop.py` | Windows 本地桌面工作台主程序（PySide6，支持源码运行与 PyInstaller `.exe` 冻结态自举） |
| `easycolab_t4_app.py` | 云端多模态 Gradio 服务端（7 生图 + 2 视频 + 5 语音 + FFmpeg 合成 + 双卡隔离 + 闲置看门狗） |
| `kaggle_bridge.py` | Kaggle API 桥接层（支持新版 `KGAT_` Token 与 `kaggle.json`、实时 GPU 额度查询、2s Quick Save、排队清理与信标回传） |
| `t4_colab_bridge.py` | Google Colab 桥接层（OAuth 多账号本地归档切换、免网页唤醒与实例释放） |
| `EasyColab_ModelScope_AMD192G.ipynb` | 魔搭 ModelScope AMD 192G (ROCm) / NV 24G 专版 Notebook（满血 BF16 + 国内镜像 + `cloudflared` 隧道） |
| `EasyColab_Kaggle_T4x2.ipynb` | Kaggle 双卡 T4×2 手动上传/独立运行专版 Notebook |
| `EasyColab_T4_Server.ipynb` | Google Colab 免费 T4 手动上传/独立运行专版 Notebook |
| `build_exe.py` | PyInstaller `--onedir` 绿色版 `.exe` 与 `.zip` 一键构建脚本 |
| `.github/workflows/build-windows.yml` | GitHub Actions 自动编译与发布 Windows `.exe` 工作流 |

---

## 🛠️ Kaggle 常见避坑速查

1. **`Draft Session Starting …` 卡住超过 2 分钟不动**：在网页右侧 **Session options → Accelerator** 先切换为 **`None`**（强制取消假死会话），看到 `Session stopped.` 后再切回 **`GPU T4 x2`** 并点击 **Run All**，通常 25 秒内即可完成分配。
2. **首次创建 Notebook 无法联网下载依赖**：确认右侧 **Session options → Internet** 开关已勾选（需在 Kaggle 账号设置完成手机号验证）。
3. **为何不用 Kaggle 批处理队列后台全自动启动**：实测 Kaggle 免费批处理 GPU 队列极易长期 `QUEUED`，而交互热池约 25 秒即可拿到双卡 T4×2；同时公开 API 不开放交互式启动接口，因此采用「2 秒 Quick Save + 自动打开页面点一次 Run All + 云端自动回传」的最优折中方案。
4. **本地凭据安全**：所有 Google OAuth 凭据与 Kaggle Token 仅保存在你本机用户目录（`~/.kaggle/`、系统 Keyring 与本地配置），不会上传至任何第三方服务器。

---

## ⚖️ 免责声明与开源协议

- **开源协议**：本项目源码基于 **[Apache License 2.0](./LICENSE)** 发布；组件致谢与第三方许可说明见 [NOTICE](./NOTICE)（桌面端 GUI 依赖 `PySide6`，遵循 LGPL-3.0 动态链接）。
- **无内置模型权重**：本仓库不包含也不分发任何第三方 AI 模型权重，所有模型均由用户运行时从上游官方 Hugging Face / GitHub 仓库自行拉取，须遵守各模型原始许可证。
- **合规自用**：本项目为独立社区开源工具，与 Google LLC、Kaggle Inc. 及各模型官方团队无任何隶属或背书关系。请仅在个人自有账号上合规使用，遵守 Google Colab 与 Kaggle 的平台服务条款（ToS）。
