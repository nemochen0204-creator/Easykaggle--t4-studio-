"""Cloud server CLI: pure HTTP/SSE v2 by default (<0.5s boot), optional Gradio UI/tunnel."""

from __future__ import annotations

import argparse
import inspect
import os
import secrets
import subprocess
import threading
import time
from typing import Optional

from easycolab import PROTOCOL_VERSION, __version__

from .backend import RealGpuBackend, detect_cloud_env
from .http_server import create_http_server
from .service import StudioService


def _open_gradio_share_tunnel(port: int) -> Optional[str]:
    """Reuse Gradio's frpc tunnel to expose our pure-stdlib HTTP server without loading Gradio UI."""
    try:
        from gradio import networking

        fn = getattr(networking, "setup_tunnel", None)
        if fn is None:
            return None
        sig = inspect.signature(fn)
        params = list(sig.parameters.keys())
        token = secrets.token_urlsafe(32)
        kwargs = {}
        positional = []
        mapping = {
            "local_host": "127.0.0.1",
            "local_port": int(port),
            "share_token": token,
            "share_server_address": None,
            "share_server_tls_certificate": None,
        }
        for name in params:
            if name in mapping:
                kwargs[name] = mapping[name]
        if kwargs:
            url = fn(**kwargs)
        else:
            url = fn("127.0.0.1", int(port), token, None, None)
        if isinstance(url, str) and url.startswith("http"):
            return url.rstrip("/")
    except Exception as e:
        print(f"⚠️ 轻量 gradio.live 隧道建立失败（将回退或等待外部隧道）: {e}", flush=True)
    return None


def main(argv: Optional[list] = None) -> None:
    parser = argparse.ArgumentParser(description="EasyKaggle-T4 Studio Cloud Server v2")
    parser.add_argument("--host", default=os.environ.get("EASYCOLAB_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("EASYCOLAB_PORT", "7860") or "7860"))
    parser.add_argument("--idle-minutes", type=int, default=int(os.environ.get("EASYCOLAB_IDLE_MINUTES", "30") or "30"))
    parser.add_argument(
        "--with-gradio",
        action="store_true",
        default=os.environ.get("EASYCOLAB_WITH_GRADIO", "0") == "1",
        help="同时启动可选 Gradio Web 调试面板（默认关闭以实现秒级冷启动）",
    )
    parser.add_argument(
        "--gradio-tunnel",
        action="store_true",
        default=(os.environ.get("EASYCOLAB_NO_SHARE", "0") != "1" and os.environ.get("EASYCOLAB_GRADIO_TUNNEL", "1") == "1"),
        help="无外部隧道时自动通过 frpc 暴露 *.gradio.live 地址",
    )
    args = parser.parse_args(argv)

    env = detect_cloud_env()

    def _delayed_exit() -> None:
        time.sleep(1.5)
        if env["is_kaggle"]:
            try:
                subprocess.run(["pkill", "-9", "-f", "jupyter"], check=False)
            except Exception:
                pass
            try:
                os.kill(1, 15)
            except Exception:
                pass
        os._exit(0)

    backend = RealGpuBackend(env_info=env)
    service = StudioService(
        backend,
        base_dir=env["base_dir"],
        log_file=env["log_file"],
        idle_minutes=args.idle_minutes,
        shutdown_cb=_delayed_exit,
        start_watchdog=True,
    )
    backend._log = service.log_line

    if args.with_gradio:
        from .gradio_ui import launch_gradio_ui

        print(f"🚀 EasyKaggle-T4 Studio v{__version__} ({PROTOCOL_VERSION}) · Gradio 调试模式监听 {args.host}:{args.port}...", flush=True)
        launch_gradio_ui(service, host=args.host, port=args.port, share=args.gradio_tunnel)
        return

    httpd = create_http_server(service, host=args.host, port=args.port)
    print("\n" + "=" * 72, flush=True)
    print(f"⚡ EasyKaggle-T4 Studio v{__version__} ({PROTOCOL_VERSION}) 原生 HTTP+SSE 引擎已就绪", flush=True)
    print(f"📡 Local endpoint: http://{args.host}:{args.port}  (GET /ec/health, GET /ec/events)", flush=True)
    print("=" * 72 + "\n", flush=True)
    service.log_line(f"🚀 Pure HTTP+SSE v2 server listening on {args.host}:{args.port}")

    if args.gradio_tunnel:
        def _start_tunnel():
            time.sleep(0.4)
            pub_url = _open_gradio_share_tunnel(args.port)
            if pub_url:
                print(f"Running on public URL: {pub_url}", flush=True)
                service.log_line(f"🌐 gradio.live tunnel ready: {pub_url}")

        threading.Thread(target=_start_tunnel, daemon=True).start()

    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.shutdown()
        httpd.server_close()
        service.close()


if __name__ == "__main__":
    main()
