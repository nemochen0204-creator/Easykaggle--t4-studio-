#!/usr/bin/env python3
"""
EasyKaggle-T4 Studio v2 — Cloud Server Entrypoint

Runs the zero-dependency HTTP+SSE v2 engine (`ec-http-v2`) by default for sub-second
cold start. Pass `--with-gradio` (or set `EASYCOLAB_WITH_GRADIO=1`) to also launch the
optional Gradio debug UI.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_APP_ROOT = Path(__file__).resolve().parent
if str(_APP_ROOT) not in sys.path:
    sys.path.insert(0, str(_APP_ROOT))

from easycolab.server.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
