"""Canonical local paths and atomic settings store shared by Desktop and MCP."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .registry import NODE_ORDER

DEFAULT_KAGGLE_NB_URL = "https://www.kaggle.com/code"


@dataclass
class LocalPaths:
    is_frozen: bool
    app_dir: Path
    resource_dir: Path
    out_root: Path
    img_dir: Path
    vid_dir: Path
    aud_dir: Path
    mux_dir: Path
    fallback_out_root: Path
    settings_file: Path
    fallback_settings_file: Path
    log_file: Path

    def ensure_dirs(self) -> None:
        for d in (
            self.out_root,
            self.img_dir,
            self.vid_dir,
            self.aud_dir,
            self.mux_dir,
            self.fallback_out_root,
            self.log_file.parent,
        ):
            try:
                d.mkdir(parents=True, exist_ok=True)
            except Exception:
                pass

    def resolve_asset(self, filename: str) -> Path:
        cand = self.app_dir / filename
        if cand.is_file():
            return cand
        return self.resource_dir / filename


def detect_local_paths(repo_root: Optional[Path] = None) -> LocalPaths:
    is_frozen = bool(getattr(sys, "frozen", False))
    if repo_root is not None:
        app_dir = Path(repo_root).resolve()
    elif is_frozen:
        app_dir = Path(sys.executable).resolve().parent
    else:
        # easycolab/core/config.py -> repo root is 2 levels up
        app_dir = Path(__file__).resolve().parents[2]
    resource_dir = Path(getattr(sys, "_MEIPASS", app_dir))
    out_root = Path(os.path.expanduser("~")) / "Videos" / "EasyColab_T4"
    fallback_out_root = app_dir / "outputs"
    log_file = (out_root / "logs" / "desktop.log") if is_frozen else (app_dir / "logs" / "desktop.log")
    return LocalPaths(
        is_frozen=is_frozen,
        app_dir=app_dir,
        resource_dir=resource_dir,
        out_root=out_root,
        img_dir=out_root / "images",
        vid_dir=out_root / "videos",
        aud_dir=out_root / "audio",
        mux_dir=out_root / "muxed",
        fallback_out_root=fallback_out_root,
        settings_file=out_root / "settings.json",
        fallback_settings_file=app_dir / "settings.json",
        log_file=log_file,
    )


def is_dir_writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".ec_write_test_{os.getpid()}.tmp"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except Exception:
        return False


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".ec_tmp_", suffix=".json", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


@dataclass
class AppSettings:
    active_node: str = "colab"
    node_urls: Dict[str, str] = field(default_factory=lambda: {k: "" for k in NODE_ORDER})
    kaggle_nb_url: str = DEFAULT_KAGGLE_NB_URL
    idle_minutes: int = 30
    relay_ch: str = ""
    relay_beacon_url: str = ""

    def active_url(self) -> str:
        return (self.node_urls.get(self.active_node) or "").strip().rstrip("/")

    def set_node_url(self, node_id: str, url: str) -> None:
        if node_id in NODE_ORDER:
            self.node_urls[node_id] = (url or "").strip().rstrip("/")

    def to_dict(self) -> Dict[str, object]:
        normalized = {k: (self.node_urls.get(k) or "").strip() for k in NODE_ORDER}
        return {
            "active_node": self.active_node if self.active_node in NODE_ORDER else "colab",
            "node_urls": normalized,
            "kaggle_nb_url": (self.kaggle_nb_url or DEFAULT_KAGGLE_NB_URL).strip(),
            "gradio_url": normalized.get(self.active_node, ""),
            "idle_minutes": max(0, int(self.idle_minutes)),
            "relay_ch": (self.relay_ch or "").strip(),
            "relay_beacon_url": (self.relay_beacon_url or "").strip(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "AppSettings":
        urls = {k: "" for k in NODE_ORDER}
        raw_urls = data.get("node_urls")
        if isinstance(raw_urls, dict):
            for k in NODE_ORDER:
                v = str(raw_urls.get(k) or "").strip()
                if v:
                    urls[k] = v
        legacy_u = str(data.get("gradio_url") or "").strip()
        if legacy_u and not urls["colab"]:
            urls["colab"] = legacy_u
        active = str(data.get("active_node") or "colab").strip()
        if active not in NODE_ORDER:
            active = "colab"
        idle_raw = data.get("idle_minutes")
        try:
            idle_min = max(0, int(idle_raw)) if idle_raw is not None else 30
        except Exception:
            idle_min = 30
        return cls(
            active_node=active,
            node_urls=urls,
            kaggle_nb_url=str(data.get("kaggle_nb_url") or DEFAULT_KAGGLE_NB_URL).strip() or DEFAULT_KAGGLE_NB_URL,
            idle_minutes=idle_min,
            relay_ch=str(data.get("relay_ch") or "").strip(),
            relay_beacon_url=str(data.get("relay_beacon_url") or "").strip(),
        )


class SettingsStore:
    """Reads the freshest settings.json and atomically keeps primary/fallback in sync."""

    def __init__(self, primary: Path, fallback: Optional[Path] = None):
        self.primary = Path(primary)
        self.fallback = Path(fallback) if fallback is not None else None

    def _candidates(self) -> List[Path]:
        cands = [self.primary]
        if self.fallback is not None and self.fallback != self.primary:
            cands.append(self.fallback)
        return cands

    def load(self) -> AppSettings:
        existing = [p for p in self._candidates() if p.is_file()]
        existing.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for path in existing:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return AppSettings.from_dict(data)
            except Exception:
                continue
        return AppSettings()

    def save(self, settings: AppSettings) -> Path:
        payload = json.dumps(settings.to_dict(), ensure_ascii=False, indent=2) + "\n"
        wrote: Optional[Path] = None
        try:
            _atomic_write_text(self.primary, payload)
            wrote = self.primary
        except Exception:
            pass
        if self.fallback is not None and self.fallback != self.primary:
            if wrote is None or self.fallback.is_file():
                try:
                    _atomic_write_text(self.fallback, payload)
                    if wrote is None:
                        wrote = self.fallback
                except Exception:
                    pass
        if wrote is None:
            raise PermissionError(f"Unable to write settings to {self.primary} or {self.fallback}")
        return wrote

    def resolve_cloud_url(self, explicit_url: str = "", env_var: str = "EASYCOLAB_URL") -> str:
        u = (explicit_url or os.environ.get(env_var) or "").strip().rstrip("/")
        if u.startswith("http://") or u.startswith("https://"):
            return u
        settings = self.load()
        cand = settings.active_url()
        if cand.startswith("http://") or cand.startswith("https://"):
            return cand
        for k in ("amd_radeon", "modelscope", "kaggle", "colab", "custom"):
            v = (settings.node_urls.get(k) or "").strip().rstrip("/")
            if v.startswith("http://") or v.startswith("https://"):
                return v
        return ""


def save_bytes_with_fallback(
    content: bytes,
    primary_dir: Path,
    fallback_dir: Path,
    filename: str,
    explicit_path: str = "",
) -> Path:
    if explicit_path:
        dst = Path(explicit_path).expanduser().resolve()
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(content)
        return dst
    try:
        primary_dir.mkdir(parents=True, exist_ok=True)
        dst = primary_dir / filename
        dst.write_bytes(content)
        return dst
    except PermissionError:
        fallback_dir.mkdir(parents=True, exist_ok=True)
        dst = fallback_dir / filename
        dst.write_bytes(content)
        return dst


def list_recent_outputs(dirs: Sequence[Path], limit: int = 40) -> List[Path]:
    files: List[Path] = []
    seen_dirs = set()
    for d in dirs:
        try:
            resolved = d.resolve()
        except Exception:
            resolved = d
        if resolved in seen_dirs or not d.is_dir():
            continue
        seen_dirs.add(resolved)
        try:
            files.extend(p for p in d.iterdir() if p.is_file() and not p.name.startswith("."))
        except Exception:
            pass
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files[: max(1, int(limit))]
