"""Deterministic .ipynb generator so all 3 cloud notebooks stay 100% synced with source."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from .bundler import build_cloud_launcher

NOTEBOOK_TARGETS: Dict[str, Dict[str, object]] = {
    "EasyColab_T4_Server.ipynb": {
        "platform": "colab",
        "title": "⚡ EasyKaggle-T4 Studio v2 · Google Colab T4 极速启动本",
        "subtitle": "由 `easycolab.providers.notebook_gen` 自动生成（单一真源 · 纯 HTTP+SSE v2 异步队列引擎）。点击「全部运行」等待输出公网链接即可直连桌面端 / MCP。",
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
        },
    },
    "EasyColab_Kaggle_T4x2.ipynb": {
        "platform": "kaggle",
        "title": "⚡ EasyKaggle-T4 Studio v2 · Kaggle 双卡 T4×2 专版",
        "subtitle": "由 `easycolab.providers.notebook_gen` 自动生成（单一真源 · 纯 HTTP+SSE v2）。确认右侧 Accelerator=GPU T4 x2 且 Internet=ON，直接 Run All 即可。",
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True},
        },
    },
    "EasyColab_ModelScope_AMD192G.ipynb": {
        "platform": "modelscope",
        "title": "⚡ EasyKaggle-T4 Studio v2 · 魔搭 / AMD Radeon Cloud 极速专版",
        "subtitle": "由 `easycolab.providers.notebook_gen` 自动生成（单一真源 · 持久 ec_venv + 免 Gradio 纯 HTTP/SSE v2）。直接运行下方 Cell 即可拉起公网直连地址。",
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
    },
}


def render_notebook_dict(filename: str, *, repo_root: Path | None = None) -> Dict[str, object]:
    spec = NOTEBOOK_TARGETS[filename]
    code = build_cloud_launcher(str(spec["platform"]), repo_root=repo_root)
    return {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": spec["metadata"],
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [f"# {spec['title']}\n", "\n", f"{spec['subtitle']}\n"],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": code.splitlines(keepends=True),
            },
        ],
    }


def sync_all_notebooks(repo_root: Path | None = None, *, check_only: bool = False) -> List[str]:
    root = Path(repo_root).resolve() if repo_root else Path(__file__).resolve().parents[2]
    drifted: List[str] = []
    for fname in NOTEBOOK_TARGETS:
        dst = root / fname
        expected = json.dumps(render_notebook_dict(fname, repo_root=root), ensure_ascii=False, indent=1) + "\n"
        current = dst.read_text(encoding="utf-8") if dst.is_file() else ""
        if current != expected:
            drifted.append(fname)
            if not check_only:
                dst.write_text(expected, encoding="utf-8")
    return drifted


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or verify synced cloud notebooks")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if any notebook drifted from source")
    args = parser.parse_args()
    drifted = sync_all_notebooks(check_only=args.check)
    if args.check:
        if drifted:
            raise SystemExit(f"Notebooks out of sync: {', '.join(drifted)}")
        print("OK: all notebooks are synced with easycolab source.")
    else:
        print(f"Synced notebooks ({len(drifted)} updated): {', '.join(drifted) if drifted else 'none changed'}")


if __name__ == "__main__":
    main()
