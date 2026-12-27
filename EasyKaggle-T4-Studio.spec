# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files

_ROOT = Path(SPECPATH).resolve()
datas = [
    (str(_ROOT / 'easycolab_t4_app.py'), '.'),
    (str(_ROOT / 'EasyColab_T4_Server.ipynb'), '.'),
    (str(_ROOT / 'EasyColab_Kaggle_T4x2.ipynb'), '.'),
    (str(_ROOT / 'EasyColab_ModelScope_AMD192G.ipynb'), '.'),
    (str(_ROOT / 'easycolab'), 'easycolab'),
    (str(_ROOT / 'LICENSE'), '.'),
    (str(_ROOT / 'NOTICE'), '.'),
]
datas += collect_data_files('colab_cli')
datas += collect_data_files('gradio_client')
datas += collect_data_files('certifi')
datas += collect_data_files('kagglesdk')


a = Analysis(
    [str(_ROOT / 'easycolab_t4_desktop.py')],
    pathex=[str(_ROOT / '.venv' / 'Lib' / 'site-packages')],
    binaries=[],
    datas=datas,
    hiddenimports=['easycolab', 'easycolab.core', 'easycolab.core.registry', 'easycolab.core.config', 'easycolab.core.os_shell', 'easycolab.client', 'easycolab.client.http_client', 'easycolab.providers', 'easycolab.providers.relay', 'easycolab.providers.bundler', 'easycolab.providers.notebook_gen', 'easycolab.desktop', 'easycolab.desktop.theme', 'easycolab.desktop.workers', 'easycolab.desktop.main_window', 't4_colab_bridge', 'kaggle_bridge', 'colab_cli', 'colab_cli.auth', 'colab_cli.client', 'colab_cli.common', 'colab_cli.contents', 'colab_cli.runtime', 'colab_cli.state', 'kaggle', 'kaggle.api', 'kaggle.api.kaggle_api_extended', 'kagglesdk', 'keyring.backends.Windows', 'gradio_client', 'websocket', 'six'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['PySide6.QtWebEngineCore', 'PySide6.QtWebEngineWidgets', 'PySide6.QtWebEngineQuick', 'PySide6.QtWebChannel', 'PySide6.Qt3DCore', 'PySide6.Qt3DRender', 'PySide6.Qt3DInput', 'PySide6.Qt3DLogic', 'PySide6.Qt3DExtras', 'PySide6.Qt3DAnimation', 'PySide6.QtQml', 'PySide6.QtQuick', 'PySide6.QtQuickWidgets', 'PySide6.QtQuick3D', 'PySide6.QtMultimedia', 'PySide6.QtMultimediaWidgets', 'PySide6.QtSql', 'PySide6.QtCharts', 'PySide6.QtGraphs', 'PySide6.QtBluetooth', 'PySide6.QtPositioning', 'PySide6.QtPdf', 'PySide6.QtPdfWidgets', 'PySide6.QtDesigner', 'PySide6.QtTest', 'PySide6.QtOpenGL', 'PySide6.QtOpenGLWidgets', 'PySide6.QtDataVisualization', 'PySide6.QtLocation', 'PySide6.QtSensors', 'PySide6.QtSerialPort', 'PySide6.QtNfc', 'PySide6.QtRemoteObjects', 'PySide6.QtScxml', 'PySide6.QtStateMachine', 'PySide6.QtTextToSpeech', 'tkinter', 'matplotlib', 'numpy', 'scipy', 'pandas', 'PIL.ImageTk'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='EasyKaggle-T4-Studio',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='EasyKaggle-T4-Studio',
)
