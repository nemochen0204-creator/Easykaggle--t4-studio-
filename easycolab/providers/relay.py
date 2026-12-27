"""Unified multi-channel cloud URL relay (api.cl1p.net stateful primary + reconnecting ppng.io + ntfy.sh)."""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Callable, Optional

import requests

CL1P_API_BASE = "https://api.cl1p.net"
PUBLIC_URL_RE = re.compile(r"https://[a-zA-Z0-9.-]+\.(?:radeon\.firstdg\.ai|trycloudflare\.com|gradio\.live)")


@dataclass(frozen=True)
class RelayChannel:
    beacon_url: str
    channel_id: str


def extract_public_url(text: str) -> str:
    if not text or len(text) > 1000:
        return ""
    m = PUBLIC_URL_RE.search(text.strip())
    return m.group(0).rstrip("/") if m else ""


def infer_node_from_url(url: str) -> Optional[str]:
    u = (url or "").strip().lower()
    if u.endswith(".radeon.firstdg.ai"):
        return "amd_radeon"
    return None


def is_url_live(url: str, timeout: float = 4.5) -> bool:
    base = (url or "").strip().rstrip("/")
    if not base.startswith("http"):
        return False
    try:
        r = requests.get(f"{base}/ec/health", timeout=timeout, allow_redirects=True)
        if r.status_code == 200:
            return True
    except Exception:
        pass
    try:
        r2 = requests.get(base, timeout=timeout, allow_redirects=True)
        return r2.status_code < 400
    except Exception:
        return False


def create_relay_channel(
    *,
    existing_ch: str = "",
    existing_beacon: str = "",
    prefix: str = "ecms_",
    reset_url: bool = False,
) -> RelayChannel:
    """Create a zero-quota stateful relay channel backed by api.cl1p.net/{channel_id}."""
    ch = (prefix + uuid.uuid4().hex) if reset_url else ((existing_ch or "").strip() or (prefix + uuid.uuid4().hex))
    beacon = f"{CL1P_API_BASE}/{ch}"
    return RelayChannel(beacon_url=beacon, channel_id=ch)


def _poll_cl1p_once(cl1p_url: str) -> str:
    """Poll api.cl1p.net mailbox (tries default/proxy first, then direct fallback)."""
    for prx in (None, {"http": "", "https": ""}):
        try:
            r = requests.get(cl1p_url, timeout=5.0, proxies=prx)
            if r.status_code == 200:
                body = (r.text or "").strip()
                if not body:
                    return ""
                if body.startswith("WAKE_URL:"):
                    return body.split("WAKE_URL:", 1)[1].strip()
                u = extract_public_url(body)
                if u:
                    return u
                return ""
        except Exception:
            continue
    return ""


def wait_for_relay_url(
    channel: RelayChannel,
    *,
    timeout_sec: float = 600.0,
    is_cancelled: Optional[Callable[[], bool]] = None,
    on_log: Optional[Callable[[str], None]] = None,
    verify_live: bool = False,
) -> dict:
    """Concurrently listen on api.cl1p.net (stateful primary), auto-reconnecting ppng.io, and ntfy.sh."""
    ppng_res: dict = {}
    stop_ev = threading.Event()
    deadline = time.time() + float(timeout_sec)

    if channel.channel_id:
        def _listen_ppng() -> None:
            # Auto-reconnect every 45s so local HTTP proxy idle timeouts never drop the pipe silently.
            while not stop_ev.is_set() and time.time() < deadline:
                try:
                    r = requests.get(f"https://ppng.io/{channel.channel_id}", timeout=45.0)
                    if r.status_code == 200 and r.text.strip():
                        txt = r.text.strip()
                        u = txt.split("WAKE_URL:", 1)[1].strip() if txt.startswith("WAKE_URL:") else extract_public_url(txt)
                        if u.startswith("http"):
                            ppng_res["url"] = u
                            return
                except Exception:
                    if stop_ev.wait(1.0):
                        return

        threading.Thread(target=_listen_ppng, daemon=True).start()

    cl1p_url = channel.beacon_url if "cl1p.net/" in (channel.beacon_url or "") else (
        f"{CL1P_API_BASE}/{channel.channel_id}" if channel.channel_id else ""
    )
    ntfy_res: dict = {}
    if channel.channel_id:
        def _listen_ntfy() -> None:
            seen_logs = set()
            while not stop_ev.is_set() and time.time() < deadline:
                try:
                    rn = requests.get(f"https://ntfy.sh/{channel.channel_id}/json?poll=1", timeout=4.0)
                    if rn.status_code == 200 and rn.text.strip():
                        for line in rn.text.splitlines():
                            if not line.strip():
                                continue
                            try:
                                ev = json.loads(line)
                            except Exception:
                                continue
                            msg = str(ev.get("message") or "").strip()
                            if msg.startswith("WAKE_URL:"):
                                u = msg.split("WAKE_URL:", 1)[1].strip()
                                if u.startswith("http"):
                                    ntfy_res["url"] = u
                                    return
                            elif msg and msg not in seen_logs:
                                seen_logs.add(msg)
                                if on_log is not None:
                                    on_log(msg)
                except Exception:
                    pass
                if stop_ev.wait(4.0):
                    return

        threading.Thread(target=_listen_ntfy, daemon=True).start()

    dead_checked: dict = {}

    def _accept(cand: str, *, trust_fresh: bool = False) -> bool:
        if not cand.startswith("http"):
            return False
        if trust_fresh or (not verify_live):
            return True
        now_ts = time.time()
        if now_ts - dead_checked.get(cand, 0.0) < 15.0:
            return False
        if is_url_live(cand):
            return True
        dead_checked[cand] = now_ts
        return False

    try:
        while time.time() < deadline:
            if is_cancelled is not None and is_cancelled():
                return {"cancelled": True}

            if ppng_res.get("url"):
                return {"url": ppng_res["url"]}
            if ntfy_res.get("url"):
                return {"url": ntfy_res["url"]}

            # Primary stateful mailbox: api.cl1p.net (0.5s direct + proxy, no race condition, no 50/day limit)
            if cl1p_url:
                u = _poll_cl1p_once(cl1p_url)
                if u and _accept(u, trust_fresh=True):
                    return {"url": u}

            time.sleep(1.5)

        return {"timeout": True}
    finally:
        stop_ev.set()
