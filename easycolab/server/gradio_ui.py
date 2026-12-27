"""Optional Gradio debug UI adapter (only imported when --with-gradio is enabled)."""

from __future__ import annotations

import inspect
import tempfile
import time
from typing import Any, Dict

from easycolab.core.registry import (
    EDGE_VOICES,
    IMAGE_MODEL_LIST,
    IMAGE_RATIOS,
    VIDEO_MODEL_LIST,
    VIDEO_RESOLUTIONS,
    resolve_image_model,
    resolve_video_model,
)

from .http_server import mount_onto_fastapi
from .service import StudioService


def launch_gradio_ui(
    service: StudioService,
    *,
    host: str = "0.0.0.0",
    port: int = 7860,
    share: bool = True,
) -> None:
    import gradio as gr

    img_labels = [m.api_label for m in IMAGE_MODEL_LIST]
    vid_labels = [m.api_label for m in VIDEO_MODEL_LIST]

    def _run_img(model_label, prompt, neg_prompt, ratio_label, steps, cfg_scale, seed, randomize_seed):
        rec = service.run_task_sync(
            "image",
            {
                "model_label": model_label,
                "prompt": prompt,
                "neg_prompt": neg_prompt,
                "ratio_label": ratio_label,
                "steps": steps,
                "cfg_scale": cfg_scale,
                "seed": seed,
                "randomize_seed": randomize_seed,
            },
        )
        if rec.status == "done" and rec.result:
            r = rec.result
            return r["path"], r["log"], r.get("seed", seed), r["status_md"]
        return None, f"❌ {rec.error}", seed, service.status_markdown()

    def _run_vid(model_label, prompt, neg_prompt, init_img, res_label, num_frames, steps, cfg_scale, fps, seed, randomize_seed):
        init_path = None
        if init_img is not None:
            tmp_p = service.save_upload("gradio_i2v.png", _pil_to_png_bytes(init_img))["upload_id"]
            init_path = tmp_p
        rec = service.run_task_sync(
            "video",
            {
                "model_label": model_label,
                "prompt": prompt,
                "neg_prompt": neg_prompt,
                "init_image_upload": init_path,
                "res_label": res_label,
                "num_frames": num_frames,
                "steps": steps,
                "cfg_scale": cfg_scale,
                "fps": fps,
                "seed": seed,
                "randomize_seed": randomize_seed,
            },
        )
        if rec.status == "done" and rec.result:
            r = rec.result
            return r["path"], r["log"], r.get("seed", seed), r["status_md"]
        return None, f"❌ {rec.error}", seed, service.status_markdown()

    def _run_edge(text, voice, rate_pct, pitch_hz):
        rec = service.run_task_sync("edge_tts", {"text": text, "voice": voice, "rate_pct": rate_pct, "pitch_hz": pitch_hz})
        if rec.status == "done" and rec.result:
            return rec.result["path"], rec.result["log"], rec.result["status_md"]
        return None, f"❌ {rec.error}", service.status_markdown()

    def _on_img_change(lbl):
        s = resolve_image_model(lbl)
        return s.steps, s.cfg, f"💡 **{s.api_label}**：{s.desc}"

    def _on_vid_change(lbl):
        s = resolve_video_model(lbl)
        return s.steps, s.cfg, s.fps, f"💡 **{s.api_label}**：{s.desc}"

    with gr.Blocks(title="EasyKaggle-T4 Studio · Debug UI (v2)") as demo:
        gr.Markdown("# ⚡ EasyKaggle-T4 Studio v2（可选 Gradio 调试面板）")
        status_md = gr.Markdown(service.status_markdown())
        with gr.Row():
            btn_ref = gr.Button("刷新状态")
            btn_unload = gr.Button("释放显存")
            btn_shutdown = gr.Button("关机释放")
            btn_ref.click(fn=service.status_markdown, outputs=[status_md], api_name="get_status")
            btn_unload.click(fn=lambda: (service.unload_vram()["message"], service.status_markdown()), outputs=[gr.Textbox(visible=False), status_md], api_name="unload_vram")
            btn_shutdown.click(fn=lambda: service.shutdown()["message"], outputs=[gr.Textbox(visible=False)], api_name="shutdown_server")

        with gr.Tab("🎨 AI 生图"):
            im = gr.Dropdown(img_labels, value=img_labels[0], label="模型")
            im_desc = gr.Markdown("")
            ip = gr.Textbox(label="提示词", lines=3)
            in_ = gr.Textbox(label="反向提示词")
            ir = gr.Dropdown(list(IMAGE_RATIOS.keys()), value=list(IMAGE_RATIOS.keys())[0], label="画幅")
            with gr.Row():
                ist = gr.Slider(1, 50, value=4, step=1, label="步数")
                icfg = gr.Slider(0.0, 12.0, value=1.0, step=0.5, label="CFG")
                iseed = gr.Number(value=42, label="Seed")
                irand = gr.Checkbox(value=True, label="随机")
            ibtn = gr.Button("✨ 生成图片", variant="primary")
            iout = gr.Image(type="filepath", label="结果")
            ilog = gr.Textbox(label="日志")
            im.change(_on_img_change, [im], [ist, icfg, im_desc])
            ibtn.click(_run_img, [im, ip, in_, ir, ist, icfg, iseed, irand], [iout, ilog, iseed, status_md], api_name="generate_image")

        with gr.Tab("🎬 AI 视频"):
            vm = gr.Dropdown(vid_labels, value=vid_labels[0], label="模型")
            vm_desc = gr.Markdown("")
            vp = gr.Textbox(label="视频提示词", lines=3)
            vn = gr.Textbox(label="反向提示词")
            vi = gr.Image(type="pil", label="首帧图片 (I2V)")
            vr = gr.Dropdown(list(VIDEO_RESOLUTIONS.keys()), value=list(VIDEO_RESOLUTIONS.keys())[0], label="分辨率")
            with gr.Row():
                vf = gr.Slider(17, 81, value=33, step=4, label="帧数")
                vst = gr.Slider(15, 50, value=28, step=1, label="步数")
                vcfg = gr.Slider(1.0, 9.0, value=5.0, step=0.5, label="CFG")
                vfps = gr.Slider(12, 30, value=16, step=1, label="FPS")
                vseed = gr.Number(value=42, label="Seed")
                vrand = gr.Checkbox(value=True, label="随机")
            vbtn = gr.Button("🎬 生成视频", variant="primary")
            vout = gr.Video(label="结果")
            vlog = gr.Textbox(label="日志")
            vm.change(_on_vid_change, [vm], [vst, vcfg, vfps, vm_desc])
            vbtn.click(_run_vid, [vm, vp, vn, vi, vr, vf, vst, vcfg, vfps, vseed, vrand], [vout, vlog, vseed, status_md], api_name="generate_video")

        with gr.Tab("⚡ Edge-TTS"):
            ev = gr.Dropdown(list(EDGE_VOICES.keys()), value=list(EDGE_VOICES.keys())[0], label="音色")
            et = gr.Textbox(label="文案", lines=3)
            er = gr.Slider(-50, 50, value=0, step=5, label="语速%")
            ep = gr.Slider(-30, 30, value=0, step=2, label="音调Hz")
            ebtn = gr.Button("⚡ 生成配音", variant="primary")
            eout = gr.Audio(type="filepath", label="结果")
            elog = gr.Textbox(label="日志")
            ebtn.click(_run_edge, [et, ev, er, ep], [eout, elog, status_md], api_name="generate_edge_tts")

        # Keep legacy API endpoints registered for backward compatibility
        gr.Number(value=120, visible=False).submit(service.recent_logs, inputs=[], outputs=[], api_name="get_recent_log")

    demo.queue(default_concurrency_limit=1)
    launch_sig = inspect.signature(demo.launch)
    kwargs: Dict[str, Any] = {
        "server_name": host,
        "server_port": port,
        "share": share,
        "inline": False,
        "allowed_paths": [service.output_dir, service.base_dir, tempfile.gettempdir()],
    }
    if "prevent_thread_lock" in launch_sig.parameters:
        kwargs["prevent_thread_lock"] = True

    launched = demo.launch(**kwargs)
    fast_app = getattr(demo, "app", None)
    if fast_app is None and isinstance(launched, tuple) and launched:
        fast_app = launched[0]
    mount_onto_fastapi(fast_app, service)
    if kwargs.get("prevent_thread_lock"):
        if hasattr(demo, "block_thread"):
            demo.block_thread()
        else:
            try:
                while True:
                    time.sleep(1.0)
            except KeyboardInterrupt:
                pass


def _pil_to_png_bytes(img: Any) -> bytes:
    import io

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
