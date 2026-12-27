#!/usr/bin/env python3
"""
EasyKaggle-T4 Studio — Windows .exe 一键打包脚本 (PyInstaller --onedir)
输出：
  - dist/EasyKaggle-T4-Studio/EasyKaggle-T4-Studio.exe（绿色免安装目录，启动快、低误报）
  - dist/EasyKaggle-T4-Studio-win64.zip（可直接上传 GitHub Releases 分发）
"""

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP_NAME = "EasyKaggle-T4-Studio"
DIST_APP_DIR = ROOT / "dist" / APP_NAME
ZIP_PATH = ROOT / "dist" / f"{APP_NAME}-win64.zip"

DATA_FILES = [
    "easycolab_t4_app.py",
    "EasyColab_T4_Server.ipynb",
    "EasyColab_Kaggle_T4x2.ipynb",
    "EasyColab_ModelScope_AMD192G.ipynb",
    "LICENSE",
    "NOTICE",
]

HIDDEN_IMPORTS = [
    "easycolab",
    "easycolab.core",
    "easycolab.core.registry",
    "easycolab.core.config",
    "easycolab.core.os_shell",
    "easycolab.client",
    "easycolab.client.http_client",
    "easycolab.providers",
    "easycolab.providers.relay",
    "easycolab.providers.bundler",
    "easycolab.providers.notebook_gen",
    "easycolab.desktop",
    "easycolab.desktop.theme",
    "easycolab.desktop.workers",
    "easycolab.desktop.main_window",
    "t4_colab_bridge",
    "kaggle_bridge",
    "colab_cli",
    "colab_cli.auth",
    "colab_cli.client",
    "colab_cli.common",
    "colab_cli.contents",
    "colab_cli.runtime",
    "colab_cli.state",
    "kaggle",
    "kaggle.api",
    "kaggle.api.kaggle_api_extended",
    "kagglesdk",
    "keyring.backends.Windows",
    "gradio_client",
    "websocket",
    "six",
]

COLLECT_DATA = [
    "colab_cli",
    "gradio_client",
    "certifi",
    "kagglesdk",
]

EXCLUDES = [
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtWebChannel",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DExtras",
    "PySide6.Qt3DAnimation",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQuick3D",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtSql",
    "PySide6.QtCharts",
    "PySide6.QtGraphs",
    "PySide6.QtBluetooth",
    "PySide6.QtPositioning",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtDesigner",
    "PySide6.QtTest",
    "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets",
    "PySide6.QtDataVisualization",
    "PySide6.QtLocation",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtNfc",
    "PySide6.QtRemoteObjects",
    "PySide6.QtScxml",
    "PySide6.QtStateMachine",
    "PySide6.QtTextToSpeech",
    "tkinter",
    "matplotlib",
    "numpy",
    "scipy",
    "pandas",
    "PIL.ImageTk",
]


def main() -> None:
    for p in (ROOT / "build", DIST_APP_DIR, ZIP_PATH):
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        elif p.is_file():
            p.unlink(missing_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--windowed",
        "--onedir",
        "--name",
        APP_NAME,
    ]
    venv_site = ROOT / ".venv" / "Lib" / "site-packages"
    if venv_site.is_dir():
        cmd += ["--paths", str(venv_site)]
    for f in DATA_FILES:
        src = ROOT / f
        if src.is_file():
            cmd += ["--add-data", f"{src}{os.pathsep}."]
    pkg_dir = ROOT / "easycolab"
    if pkg_dir.is_dir():
        cmd += ["--add-data", f"{pkg_dir}{os.pathsep}easycolab"]
    for mod in HIDDEN_IMPORTS:
        cmd += ["--hidden-import", mod]
    for pkg in COLLECT_DATA:
        cmd += ["--collect-data", pkg]
    for ex in EXCLUDES:
        cmd += ["--exclude-module", ex]

    cmd.append(str(ROOT / "easycolab_t4_desktop.py"))

    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)

    # 额外将 Notebook 与云端脚本拷贝到 .exe 同级目录，方便用户点「定位 Notebook」直接找到
    for f in DATA_FILES:
        src = ROOT / f
        if src.is_file():
            shutil.copy2(src, DIST_APP_DIR / f)

    # 打包成绿色分发 zip
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in sorted(DIST_APP_DIR.rglob("*")):
            if file_path.is_file():
                rel = file_path.relative_to(ROOT / "dist")
                zf.write(file_path, rel.as_posix())

    size_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"BUILD_OK: {DIST_APP_DIR / (APP_NAME + '.exe')}")
    print(f"ZIP_OK:   {ZIP_PATH} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
