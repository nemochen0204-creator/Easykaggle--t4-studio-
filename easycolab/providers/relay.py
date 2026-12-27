"""Unified multi-channel cloud URL relay (restful-api.dev + ppng.io + ntfy.sh) & probe."""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Callable, Optional

import requests

BEACON_API_BASE = "https://api.restful-api.dev/objects"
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
    ch = (existing_ch or "").strip() or (prefix + uuid.uuid4().hex)
    beacon = (existing_beacon or "").strip()
    if not beacon:
        try:
            r = requests.post(
                BEACON_API_BASE,
                json={"name": "easykaggle_v2", "data": {"status": "waiting", "url": "", "logs": []}},
                timeout=3.0,
            )
            if r.status_code in (200, 201):
                oid = (r.json() or {}).get("id")
                if oid:
                    beacon = f"{BEACON_API_BASE}/{oid}"
        except Exception:
            pass
    elif reset_url:
        try:
            requests.put(
                beacon,
                json={"name": "easykaggle_v2", "data": {"status": "waiting", "url": "", "logs": []}},
                timeout=2.0,
            )
        except Exception:
            pass
    return RelayChannel(beacon_url=beacon, channel_id=ch)


def wait_for_relay_url(
    channel: RelayChannel,
    *,
    timeout_sec: float = 600.0,
    is_cancelled: Optional[Callable[[], bool]] = None,
    on_log: Optional[Callable[[str], None]] = None,
    verify_live: bool = True,
) -> dict:
    """Concurrently listen on ppng.io, restful-api.dev beacon, and ntfy.sh until URL arrives."""
    ppng_res: dict = {}

    if channel.channel_id:
        def _listen_ppng() -> None:
            try:
                r = requests.get(f"https://ppng.io/{channel.channel_id}", timeout=timeout_sec)
                if r.status_code == 200 and r.text.strip().startswith("WAKE_URL:"):
                    ppng_res["url"] = r.text.strip().split("WAKE_URL:", 1)[1].strip()
            except Exception:
                pass

        threading.Thread(target=_listen_ppng, daemon=True).start()

    deadline = time.time() + float(timeout_sec)
    seen_logs = set()
    dead_checked: dict = {}

    def _accept(cand: str) -> bool:
        if not cand.startswith("http"):
            return False
        if not verify_live:
            return True
        now_ts = time.time()
        if now_ts - dead_checked.get(cand, 0.0) < 15.0:
            return False
        if is_url_live(cand):
            return True
        dead_checked[cand] = now_ts
        return False

    while time.time() < deadline:
        if is_cancelled is not None and is_cancelled():
            return {"cancelled": True}

        if ppng_res.get("url"):
            return {"url": ppng_res["url"]}

        if channel.beacon_url:
            try:
                rb = requests.get(channel.beacon_url, timeout=6.0)
                if rb.status_code == 200:
                    bdata = (rb.json() or {}).get("data") or {}
                    for lg in bdata.get("logs") or []:
                        if lg and lg not in seen_logs:
                            seen_logs.add(lg)
                            if on_log is not None:
                                on_log(str(lg))
                    u = (bdata.get("url") or "").strip()
                    if _accept(u):
                        return {"url": u}
            except Exception:
                pass

        if channel.channel_id:
            try:
                rn = requests.get(f"https://ntfy.sh/{channel.channel_id}/json?poll=1", timeout=5.0)
                if rn.status_code == 200 and rn.text.strip():
                    for line in rn.text.splitlines():
                        if not line.strip():
                            continue
                        try:
                            ev = json.loads(line)
                        except Exception:
                            continue
                        msg = str(ev.get("message") or "").strip()
                        if not msg:
                            continue
                        if msg.startswith("WAKE_URL:"):
                            u = msg.split("WAKE_URL:", 1)[1].strip()
                            if _accept(u):
                                return {"url": u}
                        elif msg not in seen_logs:
                            seen_logs.add(msg)
                            if on_log is not None:
                                on_log(msg)
            except Exception:
                pass

        time.sleep(2.5)

    return {"timeout": True}
