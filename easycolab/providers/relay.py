"""Unified multi-channel cloud URL relay.

Priority order:
1. Self-owned Cloudflare Worker + KV (primary: zero third-party quota, isolated relay token, log ring)
2. Self-owned GitHub Private Gist (mirror: independent domain, channel_id guard; refuses over-privileged CLI OAuth cloud export by default)
3. Zero-config public fallbacks (api.cl1p.net + auto-reconnecting ppng.io + ntfy.sh)
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

import requests

CL1P_API_BASE = "https://api.cl1p.net"
GIST_FILENAME = "easycolab_relay.json"
CLOCK_SKEW_TOLERANCE_MS = 600_000  # 10 min tolerance against local PC vs cloud VM clock skew
PUBLIC_URL_RE = re.compile(r"https://[a-zA-Z0-9.-]+\.(?:radeon\.firstdg\.ai|trycloudflare\.com|gradio\.live)")


@dataclass(frozen=True)
class RelayConfig:
    cf_worker_url: str = ""
    cf_worker_token: str = ""
    gist_id: str = ""
    github_token: str = ""
    allow_cloud_github_token: bool = False

    @property
    def has_cf(self) -> bool:
        return bool(self.cf_worker_url.startswith("http") and self.cf_worker_token)

    @property
    def has_gist(self) -> bool:
        return bool(self.gist_id and self.github_token)

    @property
    def cloud_safe_github_token(self) -> str:
        """Never export full-account CLI OAuth tokens to third-party cloud VMs unless explicitly allowed."""
        tok = (self.github_token or "").strip()
        if not tok:
            return ""
        oauth_prefix = "gh" + "o_"
        if tok.startswith(oauth_prefix) and not self.allow_cloud_github_token:
            return ""
        return tok

    def summary_labels(self) -> List[str]:
        labels: List[str] = []
        if self.has_cf:
            labels.append("Cloudflare Worker+KV")
        if self.gist_id and self.cloud_safe_github_token:
            labels.append("GitHub Private Gist")
        if not labels:
            labels.append("api.cl1p.net + ppng/ntfy")
        return labels


@dataclass(frozen=True)
class RelayChannel:
    beacon_url: str
    channel_id: str
    cf_worker_url: str = ""
    cf_worker_token: str = ""
    gist_id: str = ""
    github_token: str = ""
    cloud_github_token: str = ""
    started_at_ms: int = 0


def _candidate_relay_config_paths(app_dir: Optional[Path] = None) -> List[Path]:
    home = Path(os.path.expanduser("~"))
    cands = [
        home / "Videos" / "EasyColab_T4" / "relay_config.json",
        home / ".easycolab_t4" / "relay_config.json",
    ]
    if app_dir is not None:
        cands.append(Path(app_dir) / "relay_config.json")
    else:
        cands.append(Path(__file__).resolve().parents[2] / "relay_config.json")
    return cands


def load_relay_config(app_dir: Optional[Path] = None) -> RelayConfig:
    """Load private Cloudflare Worker / GitHub Gist relay settings from env or gitignored relay_config.json."""
    file_data: dict = {}
    for path in _candidate_relay_config_paths(app_dir):
        if path.is_file():
            try:
                parsed = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    file_data = parsed
                    break
            except Exception:
                continue

    cf_url = (os.environ.get("EASYCOLAB_CF_RELAY_URL") or file_data.get("cf_worker_url") or "").strip().rstrip("/")
    cf_tok = (os.environ.get("EASYCOLAB_CF_RELAY_TOKEN") or file_data.get("cf_worker_token") or "").strip()
    gist_id = (os.environ.get("EASYCOLAB_GIST_ID") or file_data.get("gist_id") or "").strip()
    gh_tok = (os.environ.get("EASYCOLAB_GITHUB_TOKEN") or file_data.get("github_token") or "").strip()
    allow_cloud_gh = bool(
        os.environ.get("EASYCOLAB_ALLOW_CLOUD_GH_TOKEN") == "1"
        or file_data.get("allow_cloud_github_token") is True
    )
    return RelayConfig(
        cf_worker_url=cf_url,
        cf_worker_token=cf_tok,
        gist_id=gist_id,
        github_token=gh_tok,
        allow_cloud_github_token=allow_cloud_gh,
    )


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
    use_local_config: bool = True,
    app_dir: Optional[Path] = None,
) -> RelayChannel:
    """Create or resume a relay channel armed with CF Worker+KV, GitHub Gist, and public fallbacks."""
    is_fresh = reset_url or not (existing_ch or "").strip()
    ch = (prefix + uuid.uuid4().hex) if is_fresh else (existing_ch or "").strip()
    beacon = f"{CL1P_API_BASE}/{ch}"
    cfg = load_relay_config(app_dir) if use_local_config else RelayConfig()
    # When resuming an existing channel_id (e.g. startup or node switch), started_at_ms=0 so URLs
    # pushed before local listener attached are still accepted immediately.
    started_ms = int(time.time() * 1000) if is_fresh else 0
    return RelayChannel(
        beacon_url=beacon,
        channel_id=ch,
        cf_worker_url=cfg.cf_worker_url,
        cf_worker_token=cfg.cf_worker_token,
        gist_id=cfg.gist_id,
        github_token=cfg.github_token,
        cloud_github_token=cfg.cloud_safe_github_token,
        started_at_ms=started_ms,
    )


def push_to_cf_worker(
    channel: RelayChannel,
    *,
    url: str = "",
    log_msg: str = "",
    node: str = "",
    timeout: float = 8.0,
) -> bool:
    """Push a URL or log line to the Cloudflare Worker + KV relay."""
    if not (channel.cf_worker_url and channel.channel_id):
        return False
    endpoint = f"{channel.cf_worker_url.rstrip('/')}/ch/{channel.channel_id}"
    headers = {"Content-Type": "application/json", "User-Agent": "EasyColab/2.0"}
    if channel.cf_worker_token:
        headers["X-Relay-Token"] = channel.cf_worker_token
    payload = {"url": url, "log": log_msg, "node": node}
    for prx in (None, {"http": "", "https": ""}):
        try:
            r = requests.post(endpoint, json=payload, headers=headers, timeout=timeout, proxies=prx)
            if r.status_code == 200:
                return True
        except Exception:
            continue
    return False


def push_to_github_gist(
    channel: RelayChannel,
    *,
    url: str,
    node: str = "",
    timeout: float = 10.0,
) -> bool:
    """Mirror a fresh public URL to the private GitHub Gist mailbox with channel_id + timestamp guard."""
    tok = channel.cloud_github_token or channel.github_token
    if not (channel.gist_id and tok and channel.channel_id and url):
        return False
    endpoint = f"https://api.github.com/gists/{channel.gist_id}"
    headers = {
        "Authorization": f"Bearer {tok}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "EasyColab/2.0",
    }
    content = json.dumps(
        {
            "channel_id": channel.channel_id,
            "url": url,
            "node": node,
            "updated_at": int(time.time() * 1000),
        },
        ensure_ascii=False,
    )
    body = {"files": {GIST_FILENAME: {"content": content}}}
    for prx in (None, {"http": "", "https": ""}):
        try:
            r = requests.patch(endpoint, json=body, headers=headers, timeout=timeout, proxies=prx)
            if r.status_code in (200, 201):
                return True
        except Exception:
            continue
    return False


def _min_acceptable_ts(started_at_ms: int) -> int:
    if not started_at_ms or started_at_ms <= 0:
        return 0
    return max(0, int(started_at_ms) - CLOCK_SKEW_TOLERANCE_MS)


def _poll_cf_worker_once(
    channel: RelayChannel,
    *,
    seen_logs: set,
    on_log: Optional[Callable[[str], None]] = None,
) -> str:
    if not (channel.cf_worker_url and channel.channel_id):
        return ""
    since = _min_acceptable_ts(channel.started_at_ms)
    endpoint = f"{channel.cf_worker_url.rstrip('/')}/ch/{channel.channel_id}"
    headers = {"User-Agent": "EasyColab/2.0", "Cache-Control": "no-cache"}
    if channel.cf_worker_token:
        headers["X-Relay-Token"] = channel.cf_worker_token
    params = {"since": str(since)} if since else None
    for prx in (None, {"http": "", "https": ""}):
        try:
            r = requests.get(endpoint, params=params, headers=headers, timeout=5.0, proxies=prx)
            if r.status_code != 200:
                continue
            data = r.json()
            if not isinstance(data, dict):
                continue
            for lg in data.get("logs") or []:
                s = str(lg or "").strip()
                if s and s not in seen_logs:
                    seen_logs.add(s)
                    if on_log is not None:
                        on_log(s)
            u = str(data.get("url") or "").strip()
            if u.startswith("http"):
                return u
            return ""
        except Exception:
            continue
    return ""


def _poll_github_gist_once(channel: RelayChannel) -> str:
    tok = channel.github_token or channel.cloud_github_token
    if not (channel.gist_id and tok and channel.channel_id):
        return ""
    endpoint = f"https://api.github.com/gists/{channel.gist_id}"
    headers = {
        "Authorization": f"Bearer {tok}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "Cache-Control": "no-cache",
        "User-Agent": "EasyColab/2.0",
    }
    min_ts = _min_acceptable_ts(channel.started_at_ms)
    for prx in (None, {"http": "", "https": ""}):
        try:
            r = requests.get(endpoint, headers=headers, timeout=6.0, proxies=prx)
            if r.status_code != 200:
                continue
            data = r.json()
            files = data.get("files") or {}
            fobj = files.get(GIST_FILENAME) or {}
            raw = str(fobj.get("content") or "").strip()
            if not raw:
                return ""
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                return ""
            if str(payload.get("channel_id") or "").strip() != channel.channel_id:
                return ""
            ts = int(payload.get("updated_at") or 0)
            if min_ts and ts and ts < min_ts:
                return ""
            u = str(payload.get("url") or "").strip()
            return u if u.startswith("http") else ""
        except Exception:
            continue
    return ""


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
    """Concurrently listen on Cloudflare Worker+KV, GitHub Private Gist, and public fallbacks."""
    bg_res: dict = {}
    stop_ev = threading.Event()
    deadline = time.time() + float(timeout_sec)
    seen_logs: set = set()
    gist_tok = channel.github_token or channel.cloud_github_token
    has_private_primary = bool(channel.cf_worker_url or (channel.gist_id and gist_tok))

    # Background GitHub Private Gist poller (strictly guarded by channel_id)
    if channel.gist_id and gist_tok and channel.channel_id:
        def _listen_gist() -> None:
            while not stop_ev.is_set() and time.time() < deadline:
                u = _poll_github_gist_once(channel)
                if u.startswith("http"):
                    bg_res["url"] = u
                    bg_res["source"] = "github_gist"
                    return
                if stop_ev.wait(3.5):
                    return

        threading.Thread(target=_listen_gist, daemon=True).start()

    # Background fallbacks (ppng.io + ntfy.sh)
    if channel.channel_id:
        def _listen_ppng() -> None:
            while not stop_ev.is_set() and time.time() < deadline:
                try:
                    r = requests.get(f"https://ppng.io/{channel.channel_id}", timeout=45.0)
                    if r.status_code == 200 and r.text.strip():
                        txt = r.text.strip()
                        u = txt.split("WAKE_URL:", 1)[1].strip() if txt.startswith("WAKE_URL:") else extract_public_url(txt)
                        if u.startswith("http"):
                            bg_res["url"] = u
                            bg_res["source"] = "ppng"
                            return
                except Exception:
                    if stop_ev.wait(1.5):
                        return

        threading.Thread(target=_listen_ppng, daemon=True).start()

        if not has_private_primary:
            def _listen_ntfy() -> None:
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
                                        bg_res["url"] = u
                                        bg_res["source"] = "ntfy"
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

    cl1p_url = channel.beacon_url if "cl1p.net/" in (channel.beacon_url or "") else (
        f"{CL1P_API_BASE}/{channel.channel_id}" if channel.channel_id else ""
    )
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

    loop_idx = 0
    try:
        while time.time() < deadline:
            if is_cancelled is not None and is_cancelled():
                return {"cancelled": True}

            if bg_res.get("url"):
                return {"url": bg_res["url"], "source": bg_res.get("source", "mirror")}

            # Primary 1: Self-owned Cloudflare Worker + KV (~200ms, 100k reads/day free)
            if channel.cf_worker_url and channel.channel_id:
                u_cf = _poll_cf_worker_once(channel, seen_logs=seen_logs, on_log=on_log)
                if u_cf and _accept(u_cf, trust_fresh=True):
                    return {"url": u_cf, "source": "cloudflare_worker"}

            # Independent domain fallback: api.cl1p.net
            if cl1p_url and ((not has_private_primary) or (loop_idx % 3 == 2)):
                u_cl = _poll_cl1p_once(cl1p_url)
                if u_cl and _accept(u_cl, trust_fresh=True):
                    return {"url": u_cl, "source": "cl1p"}

            loop_idx += 1
            time.sleep(1.5)

        return {"timeout": True}
    finally:
        stop_ev.set()
