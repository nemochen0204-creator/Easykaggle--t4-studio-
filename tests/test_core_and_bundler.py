"""Unit & isolation tests for easycolab.core, bundler, and synced notebooks."""

from __future__ import annotations

import ast
import base64
import json
import subprocess
import sys
import warnings
import zlib
from pathlib import Path

from easycolab.core.config import AppSettings, SettingsStore
from easycolab.core.os_shell import clean_windows_shell_env
from easycolab.core.registry import (
    AUDIO_ENGINES,
    IMAGE_MODELS,
    NODE_PROFILES,
    VIDEO_MODELS,
    resolve_image_model,
    resolve_ratio,
    resolve_video_model,
)
from easycolab.providers.bundler import build_cloud_launcher, build_package_bundle, build_terminal_oneline
from easycolab.providers.notebook_gen import NOTEBOOK_TARGETS, sync_all_notebooks
from easycolab.providers.relay import RelayConfig, _min_acceptable_ts, extract_public_url, infer_node_from_url

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_registry_integrity_and_lookups():
    assert resolve_image_model("flux2_klein").server_key == "img_flux2_klein"
    assert resolve_image_model("img_qwen_image_21").id == "qwen_image_21"
    assert resolve_image_model("SANA-Sprint").id == "sana_sprint"
    assert resolve_video_model("ltx_i2v").mode == "i2v"
    lbl, dims = resolve_ratio("3:4")
    assert dims == (768, 1024) and "3:4" in lbl

    for nid, prof in NODE_PROFILES.items():
        for mid in prof.img_ids:
            assert mid in IMAGE_MODELS, f"{nid} references unknown image model {mid}"
        for vid in prof.vid_ids:
            assert vid in VIDEO_MODELS, f"{nid} references unknown video model {vid}"
        for aid in prof.aud_ids:
            assert aid in AUDIO_ENGINES, f"{nid} references unknown audio engine {aid}"


def test_settings_store_atomic_roundtrip_and_url_resolution(tmp_path: Path):
    primary = tmp_path / "primary" / "settings.json"
    fallback = tmp_path / "fallback" / "settings.json"
    store = SettingsStore(primary, fallback)

    s = AppSettings(active_node="amd_radeon", idle_minutes=15, relay_ch="ecms_test")
    s.set_node_url("amd_radeon", "https://rc-abc123.radeon.firstdg.ai/")
    store.save(s)

    loaded = store.load()
    assert loaded.active_node == "amd_radeon"
    assert loaded.active_url() == "https://rc-abc123.radeon.firstdg.ai"
    assert loaded.idle_minutes == 15
    assert store.resolve_cloud_url() == "https://rc-abc123.radeon.firstdg.ai"
    assert store.resolve_cloud_url("http://127.0.0.1:7860/") == "http://127.0.0.1:7860"


def test_clean_windows_shell_env_strips_python_and_pyside():
    dirty = {
        "SystemRoot": r"C:\Windows",
        "PYTHONPATH": r"h:\antigravity\easycolab-t4\.venv\Lib\site-packages",
        "QT_PLUGIN_PATH": r"h:\fake\PySide6\plugins",
        "VIRTUAL_ENV": r"h:\antigravity\easycolab-t4\.venv",
        "PATH": r"C:\Python314\DLLs;h:\antigravity\easycolab-t4\.venv\Lib\site-packages\PySide6;C:\Program Files\Git\cmd;C:\Windows\System32",
    }
    clean = clean_windows_shell_env(dirty)
    assert "PYTHONPATH" not in clean
    assert "QT_PLUGIN_PATH" not in clean
    assert "VIRTUAL_ENV" not in clean
    parts = [p.lower() for p in clean["PATH"].split(";")]
    assert r"c:\windows\system32" in parts
    assert not any("pyside6" in p or ".venv" in p or "\\dlls" in p for p in parts)


def test_relay_url_extraction():
    assert extract_public_url("👉 https://rc-12ab34.radeon.firstdg.ai/") == "https://rc-12ab34.radeon.firstdg.ai"
    assert extract_public_url("Running on https://9f8e7d6c.gradio.live") == "https://9f8e7d6c.gradio.live"
    assert infer_node_from_url("https://rc-12ab34.radeon.firstdg.ai") == "amd_radeon"
    assert infer_node_from_url("https://abc.gradio.live") is None

    # Default template launchers must never embed local private relay secrets
    code = build_cloud_launcher("kaggle", repo_root=REPO_ROOT)
    assert "_CF_TOKEN = ''" in code
    assert "_GH_TOKEN = ''" in code

    # Least-privilege guard: CLI OAuth tokens must never be exported to cloud VMs by default
    cfg_oauth = RelayConfig(gist_id="g1", github_token=("gh" + "o_fake_full_scope_token"))
    assert cfg_oauth.cloud_safe_github_token == ""
    cfg_pat = RelayConfig(gist_id="g1", github_token="fine_grained_gist_only_example")
    assert cfg_pat.cloud_safe_github_token == "fine_grained_gist_only_example"

    # Clock-skew & channel-resume guard
    assert _min_acceptable_ts(0) == 0
    assert _min_acceptable_ts(1_000_000) == 400_000


def test_cloud_launchers_compile_clean_and_bundle_runs_isolated(tmp_path: Path):
    b64_a, sha_a = build_package_bundle(REPO_ROOT)
    b64_b, sha_b = build_package_bundle(REPO_ROOT)
    assert b64_a == b64_b and sha_a == sha_b and len(sha_a) == 16

    for plat in ("kaggle", "colab", "modelscope", "amd_radeon"):
        code = build_cloud_launcher(plat, beacon_url="https://example.invalid/b", ppng_ch="ec_test", repo_root=REPO_ROOT)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ast.parse(code)
            compile(code, f"launcher_{plat}.py", "exec")
        oneline = build_terminal_oneline(code)
        assert oneline.startswith("python3 -c ")

    # Extract bundle into a fresh isolated directory and verify standalone import + /ec/health!
    manifest = json.loads(zlib.decompress(base64.b64decode(b64_a)).decode("utf-8"))
    for rel, content in manifest.items():
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")

    probe = (
        "import sys; sys.path = [sys.argv[1]] + [p for p in sys.path if 'easycolab-t4' not in p.lower()]; "
        "from easycolab.server.service import StudioService; "
        "from easycolab.server.backend import RealGpuBackend; "
        "from easycolab.server.http_server import create_http_server; "
        "svc = StudioService(RealGpuBackend(), base_dir=sys.argv[2], start_watchdog=False); "
        "h = svc.health(); svc.close(); "
        "assert h['ok'] is True and h['protocol'] == 'ec-http-v2' and isinstance(h['current_model'], str); "
        "print('ISOLATED_BUNDLE_OK')"
    )
    res = subprocess.run(
        [sys.executable, "-I", "-c", probe, str(tmp_path), str(tmp_path / "data")],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert res.returncode == 0, f"Isolated bundle failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}"
    assert "ISOLATED_BUNDLE_OK" in res.stdout


def test_all_three_notebooks_valid_and_synced_with_source():
    drifted = sync_all_notebooks(REPO_ROOT, check_only=True)
    assert drifted == [], f"Notebooks drifted from source: {drifted}"
    for fname in NOTEBOOK_TARGETS:
        p = REPO_ROOT / fname
        assert p.is_file()
        nb = json.loads(p.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert len(code_cells) == 1
        src = "".join(code_cells[0]["source"])
        ast.parse(src)
