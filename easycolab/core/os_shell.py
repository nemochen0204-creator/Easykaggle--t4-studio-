"""Windows-safe OS shell helpers, venv/DLL hygiene, and subprocess command builders."""

from __future__ import annotations

import os
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

SUBPROC_KWARGS: Dict[str, Any] = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


def apply_windows_runtime_bootstrap(repo_root: Optional[Path] = None) -> None:
    """Ensure local .venv site-packages and base DLLs are visible under Medium-IL Python."""
    if os.name != "nt":
        return
    if not getattr(sys, "frozen", False):
        root = Path(repo_root).resolve() if repo_root else Path(__file__).resolve().parents[2]
        venv_sp = root / ".venv" / "Lib" / "site-packages"
        if venv_sp.is_dir():
            sp_str = str(venv_sp)
            if sp_str not in sys.path:
                sys.path.insert(0, sp_str)
            cur_pp = os.environ.get("PYTHONPATH", "")
            if sp_str not in cur_pp.split(os.pathsep):
                os.environ["PYTHONPATH"] = (sp_str + os.pathsep + cur_pp) if cur_pp else sp_str
    dll_dir = os.path.join(sys.base_prefix, "DLLs")
    if os.path.isdir(dll_dir):
        try:
            os.add_dll_directory(dll_dir)
        except Exception:
            pass
        os.environ["PATH"] = dll_dir + os.pathsep + os.environ.get("PATH", "")


def apply_system_proxies_to_env() -> None:
    """Populate http_proxy/https_proxy from OS registry settings when unset."""
    try:
        proxies = urllib.request.getproxies()
        for key in ("http", "https"):
            val = proxies.get(key)
            if val:
                os.environ.setdefault(f"{key}_proxy", val)
                os.environ.setdefault(f"{key.upper()}_PROXY", val)
    except Exception:
        pass


def clean_windows_shell_env(base_env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Strip Python/PySide6/venv PATH pollution so explorer.exe never hits 0xc0000142."""
    env = dict(os.environ if base_env is None else base_env)
    for k in list(env.keys()):
        ku = k.upper()
        if ku.startswith(("PYTHON", "QT_", "PYSIDE", "VIRTUAL_ENV", "CONDA_")):
            env.pop(k, None)
    sysroot = env.get("SystemRoot") or r"C:\Windows"
    sys32 = os.path.join(sysroot, "System32")
    raw_path = env.get("PATH") or env.get("Path") or ""
    clean_parts = [sys32, sysroot]
    seen = {p.lower() for p in clean_parts}
    bad_markers = ("pyside6", "shiboken6", ".venv", "site-packages", "\\python3", "\\dlls")
    for part in raw_path.split(os.pathsep):
        p = part.strip()
        if not p:
            continue
        pl = p.lower().replace("/", "\\")
        if any(m in pl for m in bad_markers):
            continue
        if pl not in seen:
            seen.add(pl)
            clean_parts.append(p)
    env["PATH"] = os.pathsep.join(clean_parts)
    env.pop("Path", None)
    return env


def shell_execute_open(target: str) -> bool:
    if os.name != "nt":
        return False
    try:
        import ctypes

        rc = ctypes.windll.shell32.ShellExecuteW(None, "open", target, None, None, 1)
        return int(rc) > 32
    except Exception:
        return False


def select_path_in_os(path: Any) -> None:
    s = str(path).strip()
    if not s:
        return
    norm = os.path.normpath(os.path.abspath(s))
    if os.name != "nt":
        open_path_in_os(norm)
        return
    sysroot = os.environ.get("SystemRoot") or r"C:\Windows"
    exp = os.path.join(sysroot, "explorer.exe")
    try:
        subprocess.Popen(
            [exp, f"/select,{norm}"],
            cwd=sysroot,
            env=clean_windows_shell_env(),
            close_fds=True,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
        return
    except Exception:
        pass
    open_path_in_os(os.path.dirname(norm))


def open_path_in_os(path: Any) -> None:
    s = str(path).strip()
    if not s:
        return
    if s.startswith("http://") or s.startswith("https://"):
        if os.name == "nt":
            sysroot = os.environ.get("SystemRoot") or r"C:\Windows"
            cmd_exe = os.path.join(sysroot, "System32", "cmd.exe")
            try:
                subprocess.Popen(
                    [cmd_exe, "/c", "start", "", s],
                    cwd=sysroot,
                    env=clean_windows_shell_env(),
                    close_fds=True,
                    **SUBPROC_KWARGS,
                )
                return
            except Exception:
                pass
        import webbrowser

        if not webbrowser.open(s):
            shell_execute_open(s)
        return

    norm = os.path.normpath(os.path.abspath(s))
    if os.name == "nt":
        sysroot = os.environ.get("SystemRoot") or r"C:\Windows"
        exp = os.path.join(sysroot, "explorer.exe")
        cmd_exe = os.path.join(sysroot, "System32", "cmd.exe")
        if os.path.isdir(norm):
            subprocess.Popen(
                [exp, norm],
                cwd=sysroot,
                env=clean_windows_shell_env(),
                close_fds=True,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
            )
            return
        try:
            subprocess.Popen(
                [cmd_exe, "/c", "start", "", norm],
                cwd=sysroot,
                env=clean_windows_shell_env(),
                close_fds=True,
                **SUBPROC_KWARGS,
            )
            return
        except Exception:
            if not shell_execute_open(norm):
                os.startfile(norm)
    else:
        opener = "open" if sys.platform == "darwin" else "xdg-open"
        subprocess.Popen([opener, norm], close_fds=True)


def build_bridge_cmd(
    bridge: str,
    args: List[str],
    app_dir: Path,
    *,
    is_frozen: bool = False,
    unbuffered: bool = False,
) -> List[str]:
    if is_frozen:
        flag = "--bridge-kaggle" if bridge == "kaggle" else "--bridge-colab"
        return [sys.executable, flag] + list(args)
    script = app_dir / ("kaggle_bridge.py" if bridge == "kaggle" else "t4_colab_bridge.py")
    prefix = [sys.executable, "-u", str(script)] if unbuffered else [sys.executable, str(script)]
    return prefix + list(args)


def detect_medium_python(app_dir: Path) -> str:
    cfg = app_dir / ".venv" / "pyvenv.cfg"
    if cfg.is_file():
        for line in cfg.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("home"):
                parts = line.split("=", 1)
                if len(parts) == 2:
                    cand = Path(parts[1].strip()) / ("python.exe" if os.name == "nt" else "python3")
                    if cand.is_file():
                        return str(cand)
    return sys.executable
