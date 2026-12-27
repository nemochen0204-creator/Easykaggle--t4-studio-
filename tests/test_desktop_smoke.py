"""Headless PySide6 smoke test for EasyColabT4Desktop v2."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from easycolab.core.config import LocalPaths
from easycolab.core.registry import NODE_ORDER, NODE_PROFILES
from easycolab.desktop.main_window import EasyColabT4Desktop


def _make_tmp_paths(tmp_path: Path) -> LocalPaths:
    repo_root = Path(__file__).resolve().parents[1]
    out_root = tmp_path / "EasyColab_T4"
    return LocalPaths(
        is_frozen=False,
        app_dir=repo_root,
        resource_dir=repo_root,
        out_root=out_root,
        img_dir=out_root / "images",
        vid_dir=out_root / "videos",
        aud_dir=out_root / "audio",
        mux_dir=out_root / "muxed",
        fallback_out_root=tmp_path / "fallback_out",
        settings_file=out_root / "settings.json",
        fallback_settings_file=tmp_path / "fallback_settings.json",
        log_file=tmp_path / "desktop.log",
    )


def test_desktop_window_node_switching_presets_and_settings(tmp_path: Path):
    app = QApplication.instance() or QApplication([])
    paths = _make_tmp_paths(tmp_path)
    win = EasyColabT4Desktop(paths=paths, auto_network=False)
    try:
        assert win.node_combo.count() == len(NODE_ORDER)

        # Switch across every cloud node profile and check model/audio capability filtering
        for idx, nid in enumerate(NODE_ORDER):
            win.node_combo.setCurrentIndex(idx)
            app.processEvents()
            prof = NODE_PROFILES[nid]
            assert win.settings.active_node == nid
            assert win.img_model.count() == len(prof.img_ids)
            assert win.vid_model.count() == len(prof.vid_ids)

        # Switch to amd_radeon, save URL, verify persisted to settings.json
        amd_idx = win.node_combo.findData("amd_radeon")
        win.node_combo.setCurrentIndex(amd_idx)
        win.url_input.setText("https://rc-smoke.radeon.firstdg.ai")
        win._save_settings()
        reloaded = win.store.load()
        assert reloaded.active_node == "amd_radeon"
        assert reloaded.active_url() == "https://rc-smoke.radeon.firstdg.ai"

        # Trigger preset button and check steps/prompt updated
        win.img_preset_buttons["flux2_klein"].click()
        app.processEvents()
        assert win.img_model.currentData() == "flux2_klein"
        assert win.img_steps.value() == 4
        assert "京都" in win.img_prompt.toPlainText()

        # Verify stale URL is cleared immediately when entering wake/copy waiting state
        win.url_input.setText("https://expired-old-link.gradio.live")
        win._prepare_waiting_for_url("Kaggle T4×2")
        assert win.url_input.text() == ""
        assert "等待" in win.conn_state_lbl.text()

        # Verify disconnect increments monotonic _connect_token (superseding any in-flight retry worker)
        prev_tok = win._connect_token
        win._disconnect_client()
        assert win._connect_token > prev_tok
        assert win.btn_connect.isEnabled()
    finally:
        win.close()
        app.processEvents()
