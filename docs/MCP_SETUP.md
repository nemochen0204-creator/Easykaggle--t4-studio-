# EasyKaggle-T4 Studio · 本地 MCP Server 接入指南

通过内置的 `easycolab_mcp_server.py`，你可以让 **Antigravity / Cursor / Claude Desktop** 直接调用当前已连接的 **AMD Radeon Cloud (48G) / 魔搭 (192G) / Kaggle (T4×2) / Colab** 云端 GPU 生图并自动下载保存到本地目录。

## 1. 生成标准 MCP 配置

在仓库根目录运行：

```powershell
python easycolab_mcp_server.py --print-config
```

将输出的 `easykaggle-t4` 节点合并进你的客户端 `mcp_config.json`（无需写死云端公网 URL，每次调用时会自动读取桌面端最新的 `settings.json`；也可以通过 `env.EASYCOLAB_URL` 手动指定）。

## 2. 暴露的 MCP 工具

| 工具名 | 作用 |
| :--- | :--- |
| `get_gpu_status` | 查看云端显卡型号、显存占用、常驻模型与实时任务进度 |
| `list_image_models` | 列出支持的开源生图模型（含 `flux2_klein`、`qwen_image_21`、`sana_sprint` 等）及推荐参数 |
| `generate_image` | 调用云端 GPU 生图并自动保存到本地（支持自定义 `output_path`、画幅比例、模型别名） |
| `get_generation_progress` | 查询云端模型下载落盘进度与实时推理步数 |
| `unload_vram` | 释放云端 GPU 显存 |

## 3. 示例对话

连上 AMD Radeon Cloud 后，直接对 AI 助手说：
- “用 `flux2_klein` 帮我生成一张 3:4 的极简京都秋日旅行海报”
- “用 `qwen_image_21` 生成一张带中文大字「春山玉兰」的新中式植物志海报，保存到桌面”
