# ⚡ EasyKaggle-T4 Studio

**Google Colab 免费 T4（15GB） & Kaggle 免费双卡 T4×2（30GB 显存 · 31GB 内存 · 30h/周）本地化多模态 AI 桌面工作台（Windows PySide6）**

> 🙏 **开源致谢**：本项目的本地桌面端界面设计与“本地客户端 + 云端免费 GPU + 闲置看门狗”工作流理念，借鉴并二次改造自开源项目 **[`jayson-panganiban/easycolab`](https://github.com/jayson-panganiban/easycolab)**（Apache-2.0 协议）。原版面向 Google Colab 付费大显存卡（96GB G4 / H100 / A100）；本项目针对**零付费门槛的免费 T4 与 Kaggle 双卡 T4×2** 做了全面适配与扩展。

---

## ✨ 核心特性

- **🔀 多算力节点自由切换**：
  - **Kaggle Notebook（免费双卡 T4×2）**：`2 × 14.6GB` 显存 + `~31.3GB` 内存 + 每周 `30` 小时免费 GPU，实测实时查询剩余 GPU 额度。
  - **Google Colab（免费单卡 T4）**：`15GB` 显存 + `12.7GB` 内存，针对 12.7GB 内存 OOM 做了专门优化，支持多 Google 账号一键归档切换。
  - **自定义算力节点**：支持接入任意运行 `easycolab_t4_app.py` 的 Gradio 公网/内网 GPU 节点。
- **🚀 Kaggle 交互池极速唤醒（绕开批处理长队列）**：
  - 通过 Kaggle API 2 秒 Quick Save 同步最新服务端到独立 Notebook（不覆盖你已有的 ComfyUI 等笔记本），打开网页点一次 **Run All**，约 25 秒分配双卡 T4×2，启动后通过云端信标自动回传 `gradio.live` 链接直连本地桌面端。
- **🧩 双卡槽位隔离（T4×2 专属）**：
  - 在双卡环境下自动将**视觉模型固定在 `GPU0 (cuda:0)`**、**语音克隆模型固定在 `GPU1 (cuda:1)`**，生图与配音常驻互不踢显存。
- **🛡️ 云端独立闲置自动关机（防烧额度双保险）**：
  - 除桌面端倒计时外，云端服务端内置独立守护线程（默认 30 分钟无任务自动卸载显存并终止会话），即使本地断网或关机也不会空烧每周 30 小时额度。
- **💾 成品自动回传本地**：所有图片、视频、音频、合成 MP4 自动拉回 `%USERPROFILE%\Videos\EasyColab_T4\` 并支持历史成片双击预览。

---

## 📊 Kaggle 免费双卡 T4×2 vs Google Colab 免费 T4

| 对比项 | Kaggle Notebook（免费双卡 T4×2） | Google Colab（免费单卡 T4） |
| :--- | :--- | :--- |
| **GPU 显存** | `2 × Tesla T4`（约 **29.2 GB**，支持双卡隔离） | `1 × Tesla T4`（约 **15 GB**） |
| **系统内存 (RAM)** | **~31.3 GB**（告别 SDXL/视频内存 OOM） | **~12.7 GB**（需严格控内存） |
| **免费额度** | **每周 30 小时**（精确可见剩余时长） | 动态限额 |
| **实测开机速度** | 交互热池约 **25 秒**（避开批处理队列） | 约 10~30 秒 |
| **可用临时磁盘** | `/kaggle/working` 约 **19.5 GB** | ~70~100 GB |
| **前置要求** | Kaggle 账号手机号验证（用于开启 `Internet`） | Google 账号登录 |

---

## 🎨 内置多模态模型与引擎（全部按需云端懒加载）

| 类别 | 内置模型 / 引擎 | 特点说明 |
| :--- | :--- | :--- |
| **AI 生图（7 款）** | `RealVisXL V5.0 Lightning`、`Z-Image-Turbo (4-bit)`、`FLUX.1-schnell (4-bit NF4)`、`FLUX.1-dev (4-bit NF4 · 需 HF Token)`、`Animagine XL 4.0`、`Juggernaut X v10`、`Kolors 可图` | 覆盖 6 步写实极速出图、原生中文/海报文字直出、开源旗舰 FLUX、二次元与国潮写实 |
| **AI 视频（3 模式）** | `Wan2.1-T2V-1.3B`（中英文文生视频）、`LTX-Video 2B`（文生视频 & 首帧图生视频 I2V） | 4-bit 文本编码器 + 分块卸载防爆内存；支持将刚生成的图片一键发往 I2V |
| **语音与克隆（5 引擎）** | `Edge-TTS`、`F5-TTS`、`GPT-SoVITS`、`IndexTTS-2`、`CosyVoice 2 (0.5B)` | 覆盖 0 显存主播配音、3~10 秒零样本声音克隆与自然语言情感指令控制 |
| **一键后期** | `FFmpeg` 云端音视频合成 | 将无声 AI 视频 + 克隆人声 + BGM 一键合成有声 MP4 并回传本地 |

---

## 🚀 快速开始

### 方式一：直接下载 Windows 绿色版 `.exe`（推荐，免装 Python）

1. 前往本仓库右侧 **[Releases](../../releases)** 页面，下载 `EasyKaggle-T4-Studio-win64.zip` 并解压到任意英文路径。
2. 双击运行 **`EasyKaggle-T4-Studio.exe`**。
3. **使用 Kaggle 双卡 T4×2**：
   - 算力节点切到 **`Kaggle Notebook (双卡 T4×2 · 30GB)`**；
   - 点击 **「🔑 绑定 API Token」**（粘贴 Kaggle Settings 获取的 `KGAT_` Token 并填写你的 Kaggle 用户名，或导入 `kaggle.json`）；
   - 点击 **「🚀 一键同步并唤醒 Kaggle T4×2」** → 自动弹出 Kaggle 编辑页后确认右侧 **Session options → Internet 为开启** → 点顶部 **Run All** → 等待约 1~2 分钟后本地桌面端自动直连！
4. **使用 Google Colab 免费 T4**：
   - 算力节点选择 **`Google Colab (免费 T4 · 15GB)`**；
   - 可绑定 Google 账号尝试免网页唤醒，或点击 **「📄 定位 Notebook」** 将 `EasyColab_T4_Server.ipynb` 上传到 Colab 网页运行后粘贴 `https://xxxx.gradio.live` 链接直连。

### 方式二：从源码运行 / 自行打包 `.exe`

```bash
git clone https://github.com/nemochen0204-creator/Easykaggle--t4-studio-.git
cd Easykaggle--t4-studio-

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 启动本地桌面端
python easycolab_t4_desktop.py

# （可选）自行打包为 Windows .exe 与绿色分发 zip
pip install pyinstaller
python build_exe.py
```

---

## 🛠️ Kaggle 常见避坑速查

1. **`Draft Session Starting …` 卡住超过 2 分钟不动**：在网页右侧 **Session options → Accelerator** 先切换为 **`None`**（强制取消假死会话），看到 `Session stopped.` 后再切回 **`GPU T4 x2`** 并点击 **Run All**，通常 25 秒内即可分配成功。
2. **首次创建 Notebook 无法联网下载依赖**：检查右侧 **Session options → Internet** 是否为开启状态（需在 Kaggle 账号设置中完成手机号验证）。
3. **为何不用 Kaggle 批处理队列后台全自动运行**：实测免费层 Kaggle 批处理 GPU 队列常长期处于 `QUEUED`，而交互式热池约 25 秒即可分配双卡 T4×2，因此默认采用 Quick Save + 交互页一键 `Run All` + 云端自动回传方案。

---

## ⚖️ 免责声明与开源协议

- **开源协议**：本项目源码基于 **[Apache License 2.0](./LICENSE)** 发布；另见 [NOTICE](./NOTICE) 致谢与组件许可说明（GUI 依赖 `PySide6`，遵循 LGPL-3.0）。
- **无内置模型权重**：本仓库不包含或分发任何第三方 AI 模型权重，所有模型均由用户运行时从上游官方仓库自行拉取，请遵守各自模型许可协议。
- **合规自用**：本项目为独立社区工具，与 Google LLC、Kaggle Inc. 无任何隶属或背书关系。请仅在个人自有账号上合规自用，遵守 Google Colab 与 Kaggle 的平台服务条款（ToS），切勿滥用算力。
