#!/usr/bin/env python3
"""
EasyKaggle-T4 Studio v2 — Windows Desktop Entrypoint (PySide6)

Preserves Medium-IL .venv/DLL bootstrap and PyInstaller frozen bridge routing
(--bridge-colab / --bridge-kaggle) while delegating all UI and protocol logic
to the modular `easycolab` package.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_APP_ROOT = Path(__file__).resolve().parent
if str(_APP_ROOT) not in sys.path:
    sys.path.insert(0, str(_APP_ROOT))

from easycolab.core.os_shell import apply_system_proxies_to_env, apply_windows_runtime_bootstrap

apply_windows_runtime_bootstrap(_APP_ROOT)
apply_system_proxies_to_env()

# PyInstaller frozen subprocess router: dispatch bridges before importing PySide6
if len(sys.argv) >= 2 and sys.argv[1] in ("--bridge-colab", "--bridge-kaggle"):
    _mode = sys.argv[1]
    sys.argv = [sys.argv[0]] + sys.argv[2:]
    if _mode == "--bridge-colab":
        import t4_colab_bridge

        t4_colab_bridge.main()
    else:
        import kaggle_bridge

        kaggle_bridge.main()
    sys.exit(0)

from easycolab.desktop.main_window import EasyColabT4Desktop, run_desktop_app  # noqa: E402


def main() -> None:
    sys.exit(run_desktop_app(sys.argv))


if __name__ == "__main__":
    main()
