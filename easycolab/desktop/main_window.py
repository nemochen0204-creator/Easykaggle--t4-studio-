"""Slim PySide6 desktop main window powered by EasyColabClient, Core Registry, and Providers."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import Qt, QThread, QTimer
from PySide6.QtGui import QFont, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from easycolab.client import EasyColabClient, TaskResult
from easycolab.core.config import (
    DEFAULT_KAGGLE_NB_URL,
    AppSettings,
    LocalPaths,
    SettingsStore,
    detect_local_paths,
    is_dir_writable,
    list_recent_outputs,
)
from easycolab.core.os_shell import SUBPROC_KWARGS, build_bridge_cmd, open_path_in_os, select_path_in_os
from easycolab.core.registry import (
    AUDIO_ENGINE_ORDER,
    EDGE_VOICES,
    IMAGE_MODELS,
    IMAGE_PRESETS,
    IMAGE_RATIOS,
    NODE_ORDER,
    NODE_PROFILES,
    VIDEO_MODELS,
    VIDEO_PRESETS,
    VIDEO_RESOLUTIONS,
    get_node_profile,
)
from easycolab.providers.bundler import build_cloud_launcher, build_terminal_oneline
from easycolab.providers.relay import (
    RelayChannel,
    create_relay_channel,
    extract_public_url,
    infer_node_from_url,
    is_url_live,
    wait_for_relay_url,
)

from .theme import DARK_QSS
from .workers import CallableWorker, SubprocessStreamWorker, TaskWorker


class EasyColabT4Desktop(QMainWindow):
    def __init__(self, *, paths: Optional[LocalPaths] = None, auto_network: bool = True) -> None:
        super().__init__()
        self.paths = paths or detect_local_paths()
        self.paths.ensure_dirs()
        self.store = SettingsStore(self.paths.settings_file, self.paths.fallback_settings_file)
        self.settings = AppSettings()

        self.setWindowTitle("EasyKaggle-T4 Studio v2 · 多云 GPU 桌面工作台 (HTTP+SSE)")
        self.resize(1380, 860)
        self.setStyleSheet(DARK_QSS)

        self.client: Optional[EasyColabClient] = None
        self.active_workers: List[QThread] = []
        self._active_task_worker: Optional[TaskWorker] = None
        self._ms_listen_token: int = 0
        self._connect_token: int = 0
        self._connecting_url: str = ""
        self._last_clip_url: str = ""
        self._last_seen_clip_text: str = ""

        self.last_img_path: Optional[Path] = None
        self.last_vid_path: Optional[Path] = None
        self.last_aud_path: Optional[Path] = None
        self.last_mux_path: Optional[Path] = None

        self.last_activity_ts: float = time.time()
        self.idle_triggered: bool = False
        self.idle_timer = QTimer(self)
        self.idle_timer.setInterval(1000)
        self.idle_timer.timeout.connect(self._on_idle_tick)

        self._build_ui()
        self._load_settings()
        self._apply_node_capabilities(self.settings.active_node)
        self._init_clipboard_watcher()
        self.refresh_history_list()
        self.idle_timer.start()

        if auto_network:
            self._auto_probe_startup_url()
            if self.settings.active_node in ("modelscope", "amd_radeon") and (
                self.settings.relay_ch or self.settings.relay_beacon_url
            ):
                self._start_relay_listener(
                    create_relay_channel(
                        existing_ch=self.settings.relay_ch,
                        existing_beacon=self.settings.relay_beacon_url,
                        reset_url=False,
                        app_dir=self.paths.app_dir,
                    ),
                    target_node=self.settings.active_node,
                )
            self.refresh_auth_status()
            self.refresh_kaggle_status()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        main_lay = QHBoxLayout(root)
        main_lay.setContentsMargins(12, 12, 12, 12)
        main_lay.setSpacing(10)

        splitter = QSplitter(Qt.Horizontal)
        main_lay.addWidget(splitter)

        splitter.addWidget(self._build_left_panel())
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_image_tab(), "🎨 AI 生图")
        self.tabs.addTab(self._build_video_tab(), "🎬 AI 视频")
        self.tabs.addTab(self._build_audio_tab(), "🎙️ 语音 & 克隆")
        self.tabs.addTab(self._build_mux_tab(), "🎞️ 一键配音合成")
        splitter.addWidget(self.tabs)
        splitter.addWidget(self._build_right_panel())
        splitter.setSizes([305, 755, 310])

    def _build_left_panel(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(290)
        panel.setMaximumWidth(345)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(0, 0, 0, 0)

        title = QLabel("⚡ EasyKaggle-T4 Studio v2")
        title.setFont(QFont("Microsoft YaHei UI", 14, QFont.Bold))
        sub = QLabel("纯 HTTP+SSE 异步队列 · 多云秒级直连")
        sub.setStyleSheet("color: #94a3b8; font-size: 12px;")
        lay.addWidget(title)
        lay.addWidget(sub)

        # 1. Node switcher
        auth_box = QGroupBox("1. 算力节点切换与部署")
        auth_lay = QVBoxLayout(auth_box)
        node_row = QHBoxLayout()
        node_row.addWidget(QLabel("算力节点:"))
        self.node_combo = QComboBox()
        for nid in NODE_ORDER:
            self.node_combo.addItem(NODE_PROFILES[nid].combo_label, nid)
        node_row.addWidget(self.node_combo, stretch=1)
        auth_lay.addLayout(node_row)

        self.node_stack = QStackedWidget()
        self.node_stack.addWidget(self._build_colab_page())
        self.node_stack.addWidget(self._build_kaggle_page())
        self.node_stack.addWidget(self._build_persistent_cloud_page("modelscope"))
        self.node_stack.addWidget(self._build_persistent_cloud_page("amd_radeon"))
        self.node_stack.addWidget(self._build_custom_page())
        auth_lay.addWidget(self.node_stack)
        lay.addWidget(auth_box)

        # 2. Connection
        conn_box = QGroupBox("2. 当前节点服务连接")
        conn_lay = QVBoxLayout(conn_box)
        self.url_input = QLineEdit()
        self.url_input.setPlaceholderText("粘贴 radeon.firstdg.ai / trycloudflare.com / gradio.live")
        conn_lay.addWidget(self.url_input)
        btn_row = QHBoxLayout()
        self.btn_connect = QPushButton("连接服务")
        self.btn_connect.setObjectName("PrimaryBtn")
        self.btn_open_webui = QPushButton("浏览器打开")
        btn_row.addWidget(self.btn_connect)
        btn_row.addWidget(self.btn_open_webui)
        conn_lay.addLayout(btn_row)
        self.conn_state_lbl = QLabel("⚪ 未连接云端服务端")
        self.conn_state_lbl.setStyleSheet("color: #f59e0b;")
        self.conn_state_lbl.setWordWrap(True)
        conn_lay.addWidget(self.conn_state_lbl)
        lay.addWidget(conn_box)

        # 3. Idle & VRAM controls
        ctrl_box = QGroupBox("3. 闲置休眠与实例控制")
        ctrl_lay = QVBoxLayout(ctrl_box)
        idle_row = QHBoxLayout()
        idle_row.addWidget(QLabel("闲置自动释放:"))
        self.idle_combo = QComboBox()
        for label, mins in (("15 分钟", 15), ("30 分钟", 30), ("60 分钟", 60), ("关闭", 0)):
            self.idle_combo.addItem(label, mins)
        self.idle_combo.setCurrentIndex(1)
        idle_row.addWidget(self.idle_combo, stretch=1)
        ctrl_lay.addLayout(idle_row)

        self.idle_status_lbl = QLabel("⏳ 闲置倒计时：未连接实例")
        self.idle_status_lbl.setStyleSheet("color: #94a3b8; font-size: 12px;")
        ctrl_lay.addWidget(self.idle_status_lbl)

        self.btn_unload_vram = QPushButton("🧹 一键释放云端显存")
        self.btn_open_out_dir = QPushButton("📂 打开本地成片目录")
        self.btn_stop_colab = QPushButton("🛑 停止并释放云端实例")
        self.btn_stop_colab.setObjectName("DangerBtn")
        ctrl_lay.addWidget(self.btn_unload_vram)
        ctrl_lay.addWidget(self.btn_open_out_dir)
        ctrl_lay.addWidget(self.btn_stop_colab)
        lay.addWidget(ctrl_box)
        lay.addStretch(1)

        # Wire left-panel signals
        self.node_combo.currentIndexChanged.connect(self._on_node_changed)
        self.btn_connect.clicked.connect(lambda: self.connect_server(auto_retry=False))
        self.btn_open_webui.clicked.connect(self.open_webui_browser)
        self.btn_unload_vram.clicked.connect(self.unload_remote_vram)
        self.btn_open_out_dir.clicked.connect(self.open_local_out_dir)
        self.btn_stop_colab.clicked.connect(lambda: self.stop_remote_node(auto_triggered=False))
        self.idle_combo.currentIndexChanged.connect(self._on_idle_setting_changed)
        return panel

    def _build_colab_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 4, 0, 0)
        self.auth_status_lbl = QLabel("正在检测本地授权...")
        self.auth_status_lbl.setWordWrap(True)
        lay.addWidget(self.auth_status_lbl)
        row = QHBoxLayout()
        self.btn_refresh_auth = QPushButton("刷新")
        self.btn_bind_auth = QPushButton("绑定 / 换号")
        row.addWidget(self.btn_refresh_auth)
        row.addWidget(self.btn_bind_auth)
        lay.addLayout(row)
        self.btn_wake_t4 = QPushButton("🚀 一键唤醒免费 T4 并部署")
        self.btn_wake_t4.setObjectName("PrimaryBtn")
        self.btn_wake_t4.setMinimumHeight(36)
        lay.addWidget(self.btn_wake_t4)
        wrow = QHBoxLayout()
        btn_web = QPushButton("📒 Colab 网页")
        btn_nb = QPushButton("📄 定位 Notebook")
        wrow.addWidget(btn_web)
        wrow.addWidget(btn_nb)
        lay.addLayout(wrow)

        self.btn_refresh_auth.clicked.connect(self.refresh_auth_status)
        self.btn_bind_auth.clicked.connect(self.start_oauth_bind)
        self.btn_wake_t4.clicked.connect(self.start_wake_t4)
        btn_web.clicked.connect(lambda: open_path_in_os(NODE_PROFILES["colab"].console_url))
        btn_nb.clicked.connect(lambda: select_path_in_os(self.paths.resolve_asset("EasyColab_T4_Server.ipynb")))
        return page

    def _build_kaggle_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 4, 0, 0)
        info = QLabel("⚡ 双卡 T4×2 (30GB 显存 · 30GB 内存 · 30h/周)")
        info.setStyleSheet("color: #38bdf8; font-size: 12px;")
        info.setWordWrap(True)
        lay.addWidget(info)
        self.kaggle_nb_input = QLineEdit("")
        self.kaggle_nb_input.setPlaceholderText("可选：Kaggle Notebook URL（留空打开控制台）")
        self.kaggle_nb_input.editingFinished.connect(self._save_settings)
        lay.addWidget(self.kaggle_nb_input)
        self.btn_wake_kaggle = QPushButton("🚀 一键同步并唤醒 Kaggle T4×2")
        self.btn_wake_kaggle.setObjectName("PrimaryBtn")
        self.btn_wake_kaggle.setMinimumHeight(36)
        lay.addWidget(self.btn_wake_kaggle)
        r1 = QHBoxLayout()
        btn_web = QPushButton("🌐 Kaggle 控制台")
        self.btn_cleanup_kaggle = QPushButton("🧹 清理排队任务")
        r1.addWidget(btn_web)
        r1.addWidget(self.btn_cleanup_kaggle)
        lay.addLayout(r1)
        btn_copy = QPushButton("📋 复制一键启动 Cell（v2 单源）")
        lay.addWidget(btn_copy)
        r2 = QHBoxLayout()
        btn_nb = QPushButton("📄 Kaggle 专版")
        btn_tok = QPushButton("🔑 绑定 API Token")
        r2.addWidget(btn_nb)
        r2.addWidget(btn_tok)
        lay.addLayout(r2)
        self.kaggle_auth_lbl = QLabel("ℹ️ 网页端可直接启动；绑定 API Token 可一键唤醒")
        self.kaggle_auth_lbl.setStyleSheet("color: #94a3b8; font-size: 12px;")
        self.kaggle_auth_lbl.setWordWrap(True)
        lay.addWidget(self.kaggle_auth_lbl)

        self.btn_wake_kaggle.clicked.connect(self.start_wake_kaggle)
        btn_web.clicked.connect(self.open_kaggle_web)
        self.btn_cleanup_kaggle.clicked.connect(self.cleanup_kaggle_queued)
        btn_copy.clicked.connect(self.copy_kaggle_launcher_cell)
        btn_nb.clicked.connect(lambda: select_path_in_os(self.paths.resolve_asset("EasyColab_Kaggle_T4x2.ipynb")))
        btn_tok.clicked.connect(self.bind_kaggle_token)
        return page

    def _build_persistent_cloud_page(self, node_id: str) -> QWidget:
        is_amd = node_id == "amd_radeon"
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 4, 0, 0)
        info = QLabel(
            "🔴 AMD Radeon Cloud · W7900D 48G · ROCm 7.2\n官方 rc-tunnel 直连 + 免 Gradio 纯 HTTP/SSE 极速启动"
            if is_amd
            else "🔥 魔搭 ModelScope (AMD 192G / NV 24G)\n持久 ec_venv 零重装 + 纯 HTTP/SSE + 自动回传直连"
        )
        info.setStyleSheet("color: #38bdf8; font-size: 12px;")
        info.setWordWrap(True)
        lay.addWidget(info)

        btn_cell = QPushButton("🚀 复制一键启动 Cell（自动监听直连）")
        btn_cell.setObjectName("PrimaryBtn")
        btn_cell.setMinimumHeight(36)
        lay.addWidget(btn_cell)

        row = QHBoxLayout()
        btn_web = QPushButton("🌐 Radeon Cloud" if is_amd else "🌐 魔搭 Notebook")
        btn_nb = QPushButton("📄 ROCm 专版" if is_amd else "📄 魔搭专版")
        row.addWidget(btn_web)
        row.addWidget(btn_nb)
        lay.addLayout(row)

        btn_sh = QPushButton("💻 复制 Terminal 终端启动命令")
        lay.addWidget(btn_sh)

        status_lbl = QLabel(
            "💡 在 Radeon Cloud 启动 Notebook → 粘贴运行即可自动回传链接"
            if is_amd
            else "💡 在魔搭点启动 → 粘贴运行即可自动回传链接"
        )
        status_lbl.setStyleSheet("color: #94a3b8; font-size: 12px;")
        status_lbl.setWordWrap(True)
        lay.addWidget(status_lbl)

        if is_amd:
            self.amd_status_lbl = status_lbl
        else:
            self.ms_status_lbl = status_lbl

        btn_cell.clicked.connect(lambda: self.copy_cloud_launcher(node_id, terminal=False))
        btn_sh.clicked.connect(lambda: self.copy_cloud_launcher(node_id, terminal=True))
        btn_web.clicked.connect(lambda: open_path_in_os(NODE_PROFILES[node_id].console_url))
        btn_nb.clicked.connect(lambda: select_path_in_os(self.paths.resolve_asset("EasyColab_ModelScope_AMD192G.ipynb")))
        return page

    def _build_custom_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 4, 0, 0)
        info = QLabel("🖥️ 适用于 AutoDL / 仙宫云 / 本地独显：\n在远端运行 `python easycolab_t4_app.py` 后粘贴链接即可直连。")
        info.setStyleSheet("color: #cbd5e1; font-size: 12px;")
        info.setWordWrap(True)
        lay.addWidget(info)
        btn = QPushButton("📄 定位 easycolab_t4_app.py")
        btn.clicked.connect(lambda: select_path_in_os(self.paths.resolve_asset("easycolab_t4_app.py")))
        lay.addWidget(btn)
        lay.addStretch(1)
        return page

    def _build_right_panel(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(280)
        panel.setMaximumWidth(360)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(0, 0, 0, 0)

        # Global live task progress bar + cancel button (shared across Image/Video/Audio/Mux)
        prog_box = QGroupBox("实时任务状态 (SSE)")
        prog_lay = QVBoxLayout(prog_box)
        self.global_progress_lbl = QLabel("空闲")
        self.global_progress_lbl.setStyleSheet("color: #38bdf8; font-size: 12px;")
        self.global_progress_lbl.setWordWrap(True)
        self.global_progress_bar = QProgressBar()
        self.global_progress_bar.setRange(0, 100)
        self.global_progress_bar.setValue(0)
        self.global_progress_bar.setMaximumHeight(16)
        self.btn_cancel_task = QPushButton("⏹ 取消当前任务")
        self.btn_cancel_task.setEnabled(False)
        self.btn_cancel_task.clicked.connect(self.cancel_active_task)
        prog_lay.addWidget(self.global_progress_lbl)
        prog_lay.addWidget(self.global_progress_bar)
        prog_lay.addWidget(self.btn_cancel_task)
        lay.addWidget(prog_box)

        log_box = QGroupBox("运行日志")
        log_lay = QVBoxLayout(log_box)
        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        log_lay.addWidget(self.log_view)
        lr = QHBoxLayout()
        btn_clr = QPushButton("清空日志")
        btn_clr.clicked.connect(self.log_view.clear)
        btn_rem = QPushButton("📥 拉取云端日志")
        btn_rem.clicked.connect(self.fetch_remote_log)
        lr.addWidget(btn_clr)
        lr.addWidget(btn_rem)
        log_lay.addLayout(lr)
        lay.addWidget(log_box, stretch=3)

        hist_box = QGroupBox("本机历史成片（双击打开）")
        hist_lay = QVBoxLayout(hist_box)
        self.hist_list = QListWidget()
        self.hist_list.itemDoubleClicked.connect(self._on_hist_double_click)
        hist_lay.addWidget(self.hist_list)
        btn_ref = QPushButton("🔄 刷新成片列表")
        btn_ref.clicked.connect(self.refresh_history_list)
        hist_lay.addWidget(btn_ref)
        lay.addWidget(hist_box, stretch=2)
        return panel

    def _build_image_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.img_node_hint_lbl = QLabel("")
        self.img_node_hint_lbl.setStyleSheet("color: #38bdf8; font-size: 12px; padding-bottom: 2px;")
        self.img_node_hint_lbl.setWordWrap(True)
        lay.addWidget(self.img_node_hint_lbl)

        form = QFormLayout()
        self.img_model = QComboBox()
        form.addRow("生图模型:", self.img_model)
        self.img_ratio = QComboBox()
        self.img_ratio.addItems(list(IMAGE_RATIOS.keys()))
        form.addRow("画幅比例:", self.img_ratio)

        pr = QHBoxLayout()
        self.img_steps = QSpinBox()
        self.img_steps.setRange(1, 50)
        self.img_steps.setValue(4)
        self.img_cfg = QDoubleSpinBox()
        self.img_cfg.setRange(0.0, 12.0)
        self.img_cfg.setSingleStep(0.5)
        self.img_cfg.setValue(1.0)
        self.img_rand = QCheckBox("随机种子")
        self.img_rand.setChecked(True)
        pr.addWidget(QLabel("步数:"))
        pr.addWidget(self.img_steps)
        pr.addWidget(QLabel("CFG:"))
        pr.addWidget(self.img_cfg)
        pr.addWidget(self.img_rand)
        form.addRow("采样参数:", pr)
        lay.addLayout(form)

        preset_row = QHBoxLayout()
        self.img_preset_buttons: Dict[str, QPushButton] = {}
        for item in IMAGE_PRESETS:
            btn = QPushButton(item["button"])
            mid = item["model_id"]
            self.img_preset_buttons[mid] = btn
            btn.clicked.connect(
                lambda _=False, m=mid, p=item["prompt"], n=item["neg"]: self._fill_img_preset(m, p, n)
            )
            preset_row.addWidget(btn)
        lay.addLayout(preset_row)

        self.img_prompt = QTextEdit()
        self.img_prompt.setPlaceholderText("输入画面提示词（FLUX.2 Klein / Qwen-Image 2.1 / Z-Image 原生支持中文）...")
        self.img_prompt.setMaximumHeight(95)
        self.img_neg = QLineEdit("low quality, blurry, deformed, watermark")
        lay.addWidget(QLabel("画面提示词 (Prompt):"))
        lay.addWidget(self.img_prompt)
        lay.addWidget(QLabel("反向提示词 (Negative Prompt):"))
        lay.addWidget(self.img_neg)

        brow = QHBoxLayout()
        self.btn_gen_img = QPushButton("✨ 一键生成图片")
        self.btn_gen_img.setObjectName("PrimaryBtn")
        self.btn_gen_img.setMinimumHeight(38)
        self.btn_send_img_i2v = QPushButton("➡️ 发送至「图生视频 I2V」")
        brow.addWidget(self.btn_gen_img, stretch=2)
        brow.addWidget(self.btn_send_img_i2v, stretch=1)
        lay.addLayout(brow)

        self.img_preview = QLabel("生成后的图片将在此高清预览并自动保存到本机")
        self.img_preview.setAlignment(Qt.AlignCenter)
        self.img_preview.setMinimumHeight(280)
        self.img_preview.setStyleSheet("background-color: #0b1120; border: 1px dashed #334155; border-radius: 8px;")
        lay.addWidget(self.img_preview, stretch=1)

        self.img_model.currentIndexChanged.connect(self._on_img_model_changed)
        self.btn_gen_img.clicked.connect(self.run_generate_image)
        self.btn_send_img_i2v.clicked.connect(self.send_image_to_i2v)
        return w

    def _build_video_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.vid_node_hint_lbl = QLabel("")
        self.vid_node_hint_lbl.setStyleSheet("color: #38bdf8; font-size: 12px; padding-bottom: 2px;")
        self.vid_node_hint_lbl.setWordWrap(True)
        lay.addWidget(self.vid_node_hint_lbl)

        form = QFormLayout()
        self.vid_model = QComboBox()
        form.addRow("视频模型:", self.vid_model)
        self.vid_res = QComboBox()
        self.vid_res.addItems(list(VIDEO_RESOLUTIONS.keys()))
        form.addRow("分辨率:", self.vid_res)

        pr = QHBoxLayout()
        self.vid_frames = QSpinBox()
        self.vid_frames.setRange(17, 81)
        self.vid_frames.setValue(33)
        self.vid_fps = QSpinBox()
        self.vid_fps.setRange(12, 30)
        self.vid_fps.setValue(16)
        self.vid_steps = QSpinBox()
        self.vid_steps.setRange(15, 50)
        self.vid_steps.setValue(28)
        self.vid_cfg = QDoubleSpinBox()
        self.vid_cfg.setRange(1.0, 9.0)
        self.vid_cfg.setValue(5.0)
        for lbl, widget in (("帧数:", self.vid_frames), ("FPS:", self.vid_fps), ("步数:", self.vid_steps), ("CFG:", self.vid_cfg)):
            pr.addWidget(QLabel(lbl))
            pr.addWidget(widget)
        form.addRow("视频参数:", pr)

        i2v_row = QHBoxLayout()
        self.vid_init_path = QLineEdit()
        self.vid_init_path.setPlaceholderText("图生视频 (I2V) 首帧图片路径，可留空")
        btn_pick = QPushButton("选择图片")
        btn_pick.clicked.connect(lambda: self._pick_file(self.vid_init_path, "Images (*.png *.jpg *.jpeg *.webp)"))
        i2v_row.addWidget(self.vid_init_path)
        i2v_row.addWidget(btn_pick)
        form.addRow("首帧参考图:", i2v_row)
        lay.addLayout(form)

        prow = QHBoxLayout()
        self.vid_preset_buttons: Dict[str, QPushButton] = {}
        for item in VIDEO_PRESETS:
            mid = str(item["model_id"])
            btn = QPushButton(str(item["button"]))
            self.vid_preset_buttons[mid] = btn
            btn.clicked.connect(lambda _=False, m=mid, p=str(item["prompt"]): self._fill_vid_preset(m, p))
            prow.addWidget(btn)
        lay.addLayout(prow)

        self.vid_prompt = QTextEdit()
        self.vid_prompt.setPlaceholderText("输入视频画面与运镜描述（Wan2.1 支持中文，LTX 推荐英文）...")
        self.vid_prompt.setMaximumHeight(105)
        self.vid_neg = QLineEdit("worst quality, blurry, jittery, distorted, watermark")
        lay.addWidget(QLabel("视频提示词:"))
        lay.addWidget(self.vid_prompt)
        lay.addWidget(QLabel("反向提示词:"))
        lay.addWidget(self.vid_neg)

        self.btn_gen_vid = QPushButton("🎬 开始生成视频（异步队列 · 防超时）")
        self.btn_gen_vid.setObjectName("PrimaryBtn")
        self.btn_gen_vid.setMinimumHeight(40)
        lay.addWidget(self.btn_gen_vid)

        orow = QHBoxLayout()
        self.vid_out_lbl = QLabel("尚未生成视频")
        self.vid_out_lbl.setWordWrap(True)
        self.btn_play_vid = QPushButton("▶ 播放视频")
        self.btn_send_vid_mux = QPushButton("➡️ 发送至「配音合成」")
        self.btn_play_vid.setEnabled(False)
        self.btn_send_vid_mux.setEnabled(False)
        orow.addWidget(self.vid_out_lbl, stretch=2)
        orow.addWidget(self.btn_play_vid)
        orow.addWidget(self.btn_send_vid_mux)
        lay.addLayout(orow)
        lay.addStretch(1)

        self.vid_model.currentIndexChanged.connect(self._on_vid_model_changed)
        self.btn_gen_vid.clicked.connect(self.run_generate_video)
        self.btn_play_vid.clicked.connect(lambda: self.last_vid_path and open_path_in_os(self.last_vid_path))
        self.btn_send_vid_mux.clicked.connect(self.send_video_to_mux)
        return w

    def _build_audio_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.aud_node_hint_lbl = QLabel("")
        self.aud_node_hint_lbl.setStyleSheet("color: #38bdf8; font-size: 12px; padding-bottom: 2px;")
        self.aud_node_hint_lbl.setWordWrap(True)
        lay.addWidget(self.aud_node_hint_lbl)

        self.aud_subtabs = QTabWidget()

        # Edge-TTS
        t_edge = QWidget()
        el = QFormLayout(t_edge)
        self.edge_voice = QComboBox()
        self.edge_voice.addItems(list(EDGE_VOICES.keys()))
        self.edge_text = QTextEdit("欢迎使用 EasyKaggle-T4 Studio v2 桌面创作工作台，一键生成高清图片、创意视频和自然语音配音！")
        self.edge_text.setMaximumHeight(90)
        self.edge_rate = QSpinBox()
        self.edge_rate.setRange(-50, 50)
        self.btn_edge = QPushButton("⚡ 1 秒生成主播配音（0 显存占用）")
        self.btn_edge.setObjectName("PrimaryBtn")
        el.addRow("主播音色:", self.edge_voice)
        el.addRow("配音文案:", self.edge_text)
        el.addRow("语速调节(%):", self.edge_rate)
        el.addRow(self.btn_edge)
        self.aud_subtabs.addTab(t_edge, "⚡ Edge-TTS 主播")

        # F5-TTS
        t_f5 = QWidget()
        fl = QFormLayout(t_f5)
        self.f5_ref_path, r_f5 = self._make_file_picker("选择 3~10 秒参考音频", "Audio (*.wav *.mp3 *.m4a *.flac)")
        self.f5_ref_text = QLineEdit()
        self.f5_ref_text.setPlaceholderText("参考音频原话（可留空自动识别）")
        self.f5_gen_text = QTextEdit()
        self.f5_gen_text.setMaximumHeight(90)
        self.btn_f5 = QPushButton("🔥 F5-TTS 一键克隆并合成语音")
        self.btn_f5.setObjectName("PrimaryBtn")
        fl.addRow("参考音频:", r_f5)
        fl.addRow("参考文本:", self.f5_ref_text)
        fl.addRow("合成台词:", self.f5_gen_text)
        fl.addRow(self.btn_f5)
        self.aud_subtabs.addTab(t_f5, "🔥 F5-TTS 克隆")

        # GPT-SoVITS
        t_gsv = QWidget()
        gl = QFormLayout(t_gsv)
        self.gsv_ref_path, r_gsv = self._make_file_picker("选择 3~10 秒参考音频", "Audio (*.wav *.mp3 *.m4a *.flac)")
        lrow = QHBoxLayout()
        self.gsv_prompt_lang = QComboBox()
        self.gsv_prompt_lang.addItems(["zh", "en", "ja", "yue", "ko"])
        self.gsv_text_lang = QComboBox()
        self.gsv_text_lang.addItems(["zh", "en", "ja", "yue", "ko", "all_zh", "auto"])
        lrow.addWidget(QLabel("参考语种:"))
        lrow.addWidget(self.gsv_prompt_lang)
        lrow.addWidget(QLabel("目标语种:"))
        lrow.addWidget(self.gsv_text_lang)
        self.gsv_prompt_text = QLineEdit()
        self.gsv_gen_text = QTextEdit()
        self.gsv_gen_text.setMaximumHeight(90)
        self.btn_gsv = QPushButton("🎭 GPT-SoVITS 一键克隆合成")
        self.btn_gsv.setObjectName("PrimaryBtn")
        gl.addRow("参考音频:", r_gsv)
        gl.addRow("语种设置:", lrow)
        gl.addRow("参考文本:", self.gsv_prompt_text)
        gl.addRow("合成台词:", self.gsv_gen_text)
        gl.addRow(self.btn_gsv)
        self.aud_subtabs.addTab(t_gsv, "🎭 GPT-SoVITS")

        # IndexTTS-2
        t_idx = QWidget()
        il = QFormLayout(t_idx)
        self.idx_ref_path, r_idx = self._make_file_picker("选择 3~10 秒参考音频", "Audio (*.wav *.mp3 *.m4a *.flac)")
        self.idx_gen_text = QTextEdit()
        self.idx_gen_text.setMaximumHeight(90)
        self.idx_emo_text = QLineEdit()
        self.idx_emo_text.setPlaceholderText("可选情感提示词：如 温柔叙事 / 激动兴奋")
        self.btn_indextts = QPushButton("🎯 IndexTTS-2 一键克隆合成")
        self.btn_indextts.setObjectName("PrimaryBtn")
        il.addRow("参考音频:", r_idx)
        il.addRow("合成台词:", self.idx_gen_text)
        il.addRow("情感风格:", self.idx_emo_text)
        il.addRow(self.btn_indextts)
        self.aud_subtabs.addTab(t_idx, "🎯 IndexTTS-2")

        # CosyVoice 2
        t_cv = QWidget()
        cl = QFormLayout(t_cv)
        self.cv_ref_path, r_cv = self._make_file_picker("选择 3~10 秒参考音频", "Audio (*.wav *.mp3 *.m4a *.flac)")
        self.cv_prompt_text = QLineEdit()
        self.cv_gen_text = QTextEdit()
        self.cv_gen_text.setMaximumHeight(85)
        self.cv_instruct_text = QLineEdit()
        self.cv_instruct_text.setPlaceholderText("可选情感/方言指令：如 用四川话说")
        self.cv_speed = QDoubleSpinBox()
        self.cv_speed.setRange(0.6, 1.5)
        self.cv_speed.setSingleStep(0.05)
        self.cv_speed.setValue(1.0)
        self.btn_cosyvoice = QPushButton("🗣️ CosyVoice 2 一键合成")
        self.btn_cosyvoice.setObjectName("PrimaryBtn")
        cl.addRow("参考音频:", r_cv)
        cl.addRow("参考文本:", self.cv_prompt_text)
        cl.addRow("合成台词:", self.cv_gen_text)
        cl.addRow("情感/方言:", self.cv_instruct_text)
        cl.addRow("语速倍率:", self.cv_speed)
        cl.addRow(self.btn_cosyvoice)
        self.aud_subtabs.addTab(t_cv, "🗣️ CosyVoice 2")

        lay.addWidget(self.aud_subtabs)
        orow = QHBoxLayout()
        self.aud_out_lbl = QLabel("尚未生成音频")
        self.aud_out_lbl.setWordWrap(True)
        self.btn_play_aud = QPushButton("▶ 试听音频")
        self.btn_send_aud_mux = QPushButton("➡️ 发送至「配音合成」")
        self.btn_play_aud.setEnabled(False)
        self.btn_send_aud_mux.setEnabled(False)
        orow.addWidget(self.aud_out_lbl, stretch=2)
        orow.addWidget(self.btn_play_aud)
        orow.addWidget(self.btn_send_aud_mux)
        lay.addLayout(orow)

        self.btn_edge.clicked.connect(lambda: self.run_audio_engine("edge"))
        self.btn_f5.clicked.connect(lambda: self.run_audio_engine("f5"))
        self.btn_gsv.clicked.connect(lambda: self.run_audio_engine("gpt_sovits"))
        self.btn_indextts.clicked.connect(lambda: self.run_audio_engine("indextts2"))
        self.btn_cosyvoice.clicked.connect(lambda: self.run_audio_engine("cosyvoice2"))
        self.btn_play_aud.clicked.connect(lambda: self.last_aud_path and open_path_in_os(self.last_aud_path))
        self.btn_send_aud_mux.clicked.connect(self.send_audio_to_mux)
        return w

    def _build_mux_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addWidget(QLabel("将无声 AI 视频 + 克隆/主播配音 + 可选 BGM 一键合成为有声 MP4。"))
        form = QFormLayout()
        self.mux_vid_path, r1 = self._make_file_picker("选择视频", "Video (*.mp4 *.mov *.webm)")
        self.mux_voice_path, r2 = self._make_file_picker("选择配音", "Audio (*.wav *.mp3 *.m4a)")
        self.mux_bgm_path, r3 = self._make_file_picker("可选 BGM", "Audio (*.wav *.mp3 *.m4a)")
        form.addRow("输入视频:", r1)
        form.addRow("人声配音:", r2)
        form.addRow("背景音乐:", r3)

        vr = QHBoxLayout()
        self.mux_vvol = QDoubleSpinBox()
        self.mux_vvol.setRange(0.0, 2.0)
        self.mux_vvol.setSingleStep(0.1)
        self.mux_vvol.setValue(1.0)
        self.mux_bvol = QDoubleSpinBox()
        self.mux_bvol.setRange(0.0, 1.5)
        self.mux_bvol.setSingleStep(0.05)
        self.mux_bvol.setValue(0.25)
        self.mux_loop = QCheckBox("配音更长时自动循环视频")
        self.mux_loop.setChecked(True)
        vr.addWidget(QLabel("人声音量:"))
        vr.addWidget(self.mux_vvol)
        vr.addWidget(QLabel("BGM音量:"))
        vr.addWidget(self.mux_bvol)
        vr.addWidget(self.mux_loop)
        form.addRow("混音选项:", vr)
        lay.addLayout(form)

        self.btn_mux = QPushButton("🎬 一键合成有声视频 (MP4)")
        self.btn_mux.setObjectName("PrimaryBtn")
        self.btn_mux.setMinimumHeight(40)
        lay.addWidget(self.btn_mux)

        mr = QHBoxLayout()
        self.mux_out_lbl = QLabel("尚未合成有声成品")
        self.mux_out_lbl.setWordWrap(True)
        self.btn_play_mux = QPushButton("▶ 播放有声成品")
        self.btn_play_mux.setEnabled(False)
        mr.addWidget(self.mux_out_lbl, stretch=2)
        mr.addWidget(self.btn_play_mux)
        lay.addLayout(mr)
        lay.addStretch(1)

        self.btn_mux.clicked.connect(self.run_mux_av)
        self.btn_play_mux.clicked.connect(lambda: self.last_mux_path and open_path_in_os(self.last_mux_path))
        return w

    def _make_file_picker(self, placeholder: str, filt: str):
        row = QHBoxLayout()
        edit = QLineEdit()
        edit.setPlaceholderText(placeholder)
        btn = QPushButton("选择文件")
        btn.clicked.connect(lambda: self._pick_file(edit, filt))
        row.addWidget(edit)
        row.addWidget(btn)
        return edit, row

    # ------------------------------------------------------------------
    # Settings, Logging, Capabilities & Clipboard Watcher
    # ------------------------------------------------------------------
    def log(self, msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        self.log_view.append(line)
        try:
            with open(self.paths.log_file, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass

    def _pick_file(self, edit: QLineEdit, filt: str) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择文件", str(self.paths.out_root), filt)
        if path:
            edit.setText(path)

    def _load_settings(self) -> None:
        self.settings = self.store.load()
        self.kaggle_nb_input.setText(self.settings.kaggle_nb_url)
        self.node_combo.blockSignals(True)
        idx = self.node_combo.findData(self.settings.active_node)
        if idx >= 0:
            self.node_combo.setCurrentIndex(idx)
            self.node_stack.setCurrentIndex(idx)
        self.node_combo.blockSignals(False)
        self.url_input.setText(self.settings.active_url())
        iidx = self.idle_combo.findData(self.settings.idle_minutes)
        if iidx >= 0:
            self.idle_combo.setCurrentIndex(iidx)

    def _save_settings(self) -> None:
        self.settings.set_node_url(self.settings.active_node, self.url_input.text())
        self.settings.kaggle_nb_url = self.kaggle_nb_input.text().strip() or DEFAULT_KAGGLE_NB_URL
        self.settings.idle_minutes = int(self.idle_combo.currentData() or 0)
        try:
            self.store.save(self.settings)
        except Exception:
            pass

    def _apply_node_capabilities(self, node_id: str) -> None:
        prof = get_node_profile(node_id)

        prev_img = self.img_model.currentData()
        self.img_model.blockSignals(True)
        self.img_model.clear()
        for mid in prof.img_ids:
            spec = IMAGE_MODELS[mid]
            self.img_model.addItem(prof.img_labels.get(mid, spec.api_label), spec.id)
        r_idx = self.img_model.findData(prev_img) if prev_img else -1
        self.img_model.setCurrentIndex(r_idx if r_idx >= 0 else 0)
        self.img_model.blockSignals(False)
        self._on_img_model_changed(self.img_model.currentIndex())
        for mid, btn in self.img_preset_buttons.items():
            btn.setVisible(mid in prof.img_ids)
        self.img_node_hint_lbl.setText(prof.img_hint)

        prev_vid = self.vid_model.currentData()
        self.vid_model.blockSignals(True)
        self.vid_model.clear()
        for vid in prof.vid_ids:
            spec = VIDEO_MODELS[vid]
            self.vid_model.addItem(prof.vid_labels.get(vid, spec.api_label), spec.id)
        v_idx = self.vid_model.findData(prev_vid) if prev_vid else -1
        self.vid_model.setCurrentIndex(v_idx if v_idx >= 0 else 0)
        self.vid_model.blockSignals(False)
        self._on_vid_model_changed(self.vid_model.currentIndex())
        for vid, btn in self.vid_preset_buttons.items():
            btn.setVisible(vid in prof.vid_ids)
        self.btn_send_img_i2v.setVisible("ltx_i2v" in prof.vid_ids)
        self.vid_node_hint_lbl.setText(prof.vid_hint)

        aud_set = set(prof.aud_ids)
        first_vis = 0
        found = False
        for tidx, eid in enumerate(AUDIO_ENGINE_ORDER):
            vis = eid in aud_set
            self.aud_subtabs.setTabVisible(tidx, vis)
            if vis and not found:
                first_vis = tidx
                found = True
        cur_tab = self.aud_subtabs.currentIndex()
        if 0 <= cur_tab < len(AUDIO_ENGINE_ORDER) and AUDIO_ENGINE_ORDER[cur_tab] not in aud_set:
            self.aud_subtabs.setCurrentIndex(first_vis)
        self.aud_node_hint_lbl.setText(prof.aud_hint)

    def _fill_img_preset(self, model_id: str, prompt: str, neg: str) -> None:
        idx = self.img_model.findData(model_id)
        if idx >= 0:
            self.img_model.setCurrentIndex(idx)
        self.img_prompt.setPlainText(prompt)
        self.img_neg.setText(neg)

    def _fill_vid_preset(self, model_id: str, prompt: str) -> None:
        idx = self.vid_model.findData(model_id)
        if idx >= 0:
            self.vid_model.setCurrentIndex(idx)
        self.vid_prompt.setPlainText(prompt)

    def _on_img_model_changed(self, idx: int) -> None:
        mid = self.img_model.itemData(idx)
        spec = IMAGE_MODELS.get(mid)
        if spec:
            self.img_steps.setValue(spec.steps)
            self.img_cfg.setValue(spec.cfg)

    def _on_vid_model_changed(self, idx: int) -> None:
        vid = self.vid_model.itemData(idx)
        spec = VIDEO_MODELS.get(vid)
        if spec:
            self.vid_fps.setValue(spec.fps)
            self.vid_steps.setValue(spec.steps)
            self.vid_cfg.setValue(spec.cfg)

    def _on_node_changed(self, idx: int) -> None:
        self.settings.set_node_url(self.settings.active_node, self.url_input.text())
        new_node = str(self.node_combo.currentData() or "colab")
        self.settings.active_node = new_node
        self.node_stack.setCurrentIndex(idx)
        self._apply_node_capabilities(new_node)
        self.url_input.setText(self.settings.active_url())
        self._disconnect_client()
        if new_node in ("modelscope", "amd_radeon") and (self.settings.relay_ch or self.settings.relay_beacon_url):
            self._start_relay_listener(
                create_relay_channel(
                    existing_ch=self.settings.relay_ch,
                    existing_beacon=self.settings.relay_beacon_url,
                    reset_url=False,
                    app_dir=self.paths.app_dir,
                ),
                target_node=new_node,
            )
        self.conn_state_lbl.setText(f"⚪ 已切换至 {get_node_profile(new_node).display_name}（请连接服务端）")
        self.conn_state_lbl.setStyleSheet("color: #f59e0b;")
        self._save_settings()
        self.log(f"🔀 已切换算力节点：{get_node_profile(new_node).display_name}")

    def _disconnect_client(self) -> None:
        self._connect_token += 1
        self._connecting_url = ""
        self.btn_connect.setEnabled(True)
        if self.client is not None:
            self.client.close()
            self.client = None

    def _init_clipboard_watcher(self) -> None:
        try:
            cb = QApplication.clipboard()
            if cb is not None:
                self._last_seen_clip_text = (cb.text() or "").strip()
                cb.dataChanged.connect(self._on_clipboard_changed)
            self._clip_timer = QTimer(self)
            self._clip_timer.setInterval(1500)
            self._clip_timer.timeout.connect(self._on_clipboard_changed)
            self._clip_timer.start()
        except Exception:
            pass

    def _on_clipboard_changed(self) -> None:
        try:
            txt = (QApplication.clipboard().text() or "").strip()
        except Exception:
            return
        if txt == self._last_seen_clip_text:
            return
        self._last_seen_clip_text = txt
        u = extract_public_url(txt)
        if (
            not u
            or u == self._last_clip_url
            or u == self._connecting_url
            or (self.client is not None and u == self.client.base_url)
        ):
            return
        self._last_clip_url = u
        inferred = infer_node_from_url(u)
        if inferred and self.settings.active_node != inferred:
            idx = self.node_combo.findData(inferred)
            if idx >= 0:
                self.node_combo.setCurrentIndex(idx)
        self.url_input.setText(u)
        self._save_settings()
        self.log(f"📋 已从剪贴板自动捕获公网链接并默认静默直连：{u}")
        self.connect_server(auto_retry=True)

    def _prepare_waiting_for_url(self, node_label: str) -> None:
        """Clear stale/expired URL before starting a fresh cloud wake/copy flow so dead links never mislead."""
        self._disconnect_client()
        self.url_input.clear()
        self.url_input.setPlaceholderText("⏳ 等待云端自动回传最新公网地址（收到后默认自动直连）...")
        self.conn_state_lbl.setText(f"📡 等待 {node_label} 自动回传地址（收到后默认直连，无需点击）")
        self.conn_state_lbl.setStyleSheet("color: #38bdf8;")

    def _auto_probe_startup_url(self) -> None:
        cands: List[str] = []
        try:
            u = extract_public_url(QApplication.clipboard().text() or "")
            if u:
                cands.append(u)
        except Exception:
            pass
        saved = self.url_input.text().strip().rstrip("/")
        if saved.startswith("http") and saved not in cands:
            cands.append(saved)
        if not cands:
            return

        def _probe() -> str:
            for cand in cands:
                if is_url_live(cand, timeout=3.5):
                    return cand
            return ""

        def _done(url: str) -> None:
            if self.client is not None:
                return
            if not url:
                # Stale saved URL is unreachable -> clear it so an expired link from days ago never misleads.
                if saved and self.url_input.text().strip().rstrip("/") == saved:
                    self.url_input.clear()
                    self.url_input.setPlaceholderText("⏳ 等待云端自动回传最新公网地址（收到后默认自动直连）...")
                    self.settings.set_node_url(self.settings.active_node, "")
                    self._save_settings()
                    self.conn_state_lbl.setText("⚪ 上次保存的地址已过期，已自动清空（唤醒后将自动直连）")
                    self.conn_state_lbl.setStyleSheet("color: #94a3b8;")
                    self.log(f"🧹 启动自检发现上次保存的地址已失效，已自动清空：{saved}")
                return
            self._last_clip_url = url
            inferred = infer_node_from_url(url)
            if inferred and self.settings.active_node != inferred:
                idx = self.node_combo.findData(inferred)
                if idx >= 0:
                    self.node_combo.setCurrentIndex(idx)
            self.url_input.setText(url)
            self._save_settings()
            self.log(f"⚡ 启动自检发现云端在线，自动静默直连：{url}")
            self.connect_server(auto_retry=True)

        w = CallableWorker(_probe)
        w.succeeded.connect(_done)
        self._launch_worker(w)

    # ------------------------------------------------------------------
    # Cloud Launchers & Relay Listener
    # ------------------------------------------------------------------
    def copy_kaggle_launcher_cell(self) -> None:
        try:
            ch = create_relay_channel(prefix="ec_", reset_url=True, app_dir=self.paths.app_dir)
            self.settings.relay_ch = ch.channel_id
            self.settings.relay_beacon_url = ch.beacon_url
            self._save_settings()
            self._prepare_waiting_for_url("Kaggle T4×2")
            code = build_cloud_launcher(
                "kaggle",
                beacon_url=ch.beacon_url,
                ppng_ch=ch.channel_id,
                cf_worker_url=ch.cf_worker_url,
                cf_worker_token=ch.cf_worker_token,
                gist_id=ch.gist_id,
                github_token=ch.cloud_github_token,
                repo_root=self.paths.app_dir,
            )
            self._last_seen_clip_text = code.strip()
            QApplication.clipboard().setText(code)
            self._start_relay_listener(ch, target_node="kaggle")
            self.log("📋 已复制 Kaggle T4×2 v2 一键启动 Cell（含 Cloudflare Worker + GitHub Gist 专属回传，收到后默认自动直连）。")
            QMessageBox.information(self, "已复制启动代码（自动监听中）", "已将 Kaggle v2 一键启动代码复制到剪贴板！\n在 Kaggle 粘贴运行后，最新公网地址会自动回传并静默直连，无需手动点击。")
        except Exception as e:
            QMessageBox.warning(self, "生成启动代码失败", str(e))

    def copy_cloud_launcher(self, node_id: str, *, terminal: bool = False) -> None:
        try:
            ch = create_relay_channel(
                existing_ch=self.settings.relay_ch,
                existing_beacon=self.settings.relay_beacon_url,
                reset_url=True,
                app_dir=self.paths.app_dir,
            )
            self.settings.relay_ch = ch.channel_id
            self.settings.relay_beacon_url = ch.beacon_url
            self._save_settings()
            plat = get_node_profile(node_id).display_name
            self._prepare_waiting_for_url(plat)

            code = build_cloud_launcher(
                node_id,
                beacon_url=ch.beacon_url,
                ppng_ch=ch.channel_id,
                cf_worker_url=ch.cf_worker_url,
                cf_worker_token=ch.cf_worker_token,
                gist_id=ch.gist_id,
                github_token=ch.cloud_github_token,
                repo_root=self.paths.app_dir,
            )
            text = build_terminal_oneline(code) if terminal else code
            self._last_seen_clip_text = text.strip()
            QApplication.clipboard().setText(text)
            self.log(f"📋 已复制 {plat} {'Terminal 一行命令' if terminal else '一键启动 Cell'}（Cloudflare Worker + Gist 双通道回传，收到后默认自动直连）。")
            self._start_relay_listener(ch, target_node=node_id)
            QMessageBox.information(
                self,
                "已复制 v2 启动代码（自动监听中）",
                f"已复制 {plat} 启动代码并开启 Cloudflare Worker + GitHub Gist 专属回传。\n运行后最新公网地址将自动捕获并静默直连，无需手动点击！",
            )
        except Exception as e:
            QMessageBox.warning(self, "生成启动代码失败", str(e))

    def _start_relay_listener(self, ch: RelayChannel, *, target_node: str) -> None:
        self._ms_listen_token += 1
        my_tok = self._ms_listen_token
        if target_node == "amd_radeon":
            lbl, plat = self.amd_status_lbl, "AMD Radeon Cloud"
        elif target_node == "kaggle":
            lbl, plat = self.kaggle_auth_lbl, "Kaggle T4×2"
        else:
            lbl, plat = self.ms_status_lbl, "魔搭"
        lbl.setText(f"📡 正在通过 Cloudflare Worker + Gist 监听 {plat} 回传...")
        lbl.setStyleSheet("color: #38bdf8; font-size: 12px;")

        w = CallableWorker(
            lambda: wait_for_relay_url(
                ch,
                timeout_sec=600.0,
                is_cancelled=lambda: self._ms_listen_token != my_tok,
                verify_live=False,
            )
        )

        def _done(res: dict) -> None:
            if res.get("cancelled"):
                return
            u = (res.get("url") or "").strip()
            src = str(res.get("source") or "relay")
            if u.startswith("http"):
                lbl.setText(f"🟢 已自动捕获 {plat} 链接 [{src}]：{u}")
                lbl.setStyleSheet("color: #22c55e; font-size: 12px;")
                self.settings.set_node_url(target_node, u)
                self._save_settings()
                if self.settings.active_node == target_node:
                    self.url_input.setText(u)
                    self.log(f"🎉 已通过 [{src}] 自动收到 {plat} 公网地址并默认静默直连：{u}")
                    self.connect_server(auto_retry=True)
            else:
                lbl.setText("ℹ️ 监听超时，可直接复制终端打印的公网链接（剪贴板将自动捕获并直连）")
                lbl.setStyleSheet("color: #94a3b8; font-size: 12px;")

        w.succeeded.connect(_done)
        w.failed.connect(lambda e: self.log(f"⚠️ {plat}回传监听异常：{e}"))
        self._launch_worker(w)

    # ------------------------------------------------------------------
    # Server Connection, Health, Logs, VRAM, Idle Watchdog & Shutdown
    # ------------------------------------------------------------------
    def connect_server(self, *, auto_retry: bool = False) -> None:
        url = self.url_input.text().strip().rstrip("/")
        if not url.startswith("http"):
            if not auto_retry:
                QMessageBox.warning(self, "地址无效", "请输入有效的云端公网或本地 URL！")
            return
        if auto_retry and self.client is not None and self.client.base_url == url:
            return
        if auto_retry and self._connecting_url == url:
            return

        self._connect_token += 1
        my_tok = self._connect_token
        target_node = self.settings.active_node
        self._connecting_url = url

        self._save_settings()
        self.btn_connect.setEnabled(False)
        self.conn_state_lbl.setText(
            "⏳ 收到最新地址，正在静默自动直连（隧道预热重试中）..." if auto_retry else "⏳ 正在探测云端引擎 (HTTP/SSE v2)..."
        )
        self.conn_state_lbl.setStyleSheet("color: #38bdf8;")

        def _do():
            attempts = 5 if auto_retry else 1
            last_err: Optional[Exception] = None
            for i in range(attempts):
                if self._connect_token != my_tok:
                    raise RuntimeError("__SUPERSEDED__")
                cli = EasyColabClient(url)
                try:
                    health = cli.connect()
                    return cli, health
                except Exception as e:
                    cli.close()
                    last_err = e
                    if i + 1 < attempts:
                        for _ in range(5):
                            if self._connect_token != my_tok:
                                raise RuntimeError("__SUPERSEDED__")
                            time.sleep(0.5)
            assert last_err is not None
            raise last_err

        def _ok(res) -> None:
            cli, health = res
            if my_tok != self._connect_token:
                cli.close()
                return
            self._connecting_url = ""
            self._on_connect_ok((cli, health), target_node=target_node)

        def _fail(err: str) -> None:
            if my_tok != self._connect_token or "__SUPERSEDED__" in str(err):
                return
            self._connecting_url = ""
            self._on_connect_fail(err)

        w = CallableWorker(_do)
        w.succeeded.connect(_ok)
        w.failed.connect(_fail)
        self._launch_worker(w)

    def _on_connect_ok(self, res, *, target_node: Optional[str] = None) -> None:
        self.btn_connect.setEnabled(True)
        if self.client is not None:
            self.client.close()
            self.client = None
        self.client, health = res
        node_to_save = target_node or self.settings.active_node
        self.settings.set_node_url(node_to_save, self.client.base_url)
        self._save_settings()
        self.touch_activity()
        gpu = health.get("gpu") or "GPU"
        proto = health.get("protocol") or self.client.protocol
        self.conn_state_lbl.setText(f"🟢 已连接 {get_node_profile(node_to_save).display_name}\n[{proto}] {gpu}")
        self.conn_state_lbl.setStyleSheet("color: #22c55e;")
        self.log(f"✅ 已连接 [{proto}] {self.client.base_url}\n{health.get('status_md', '')}")
        self._sync_remote_idle_timeout()

    def _on_connect_fail(self, err: str) -> None:
        self.btn_connect.setEnabled(True)
        self._disconnect_client()
        self.conn_state_lbl.setText("🔴 连接失败，请确认云端服务已启动")
        self.conn_state_lbl.setStyleSheet("color: #ef4444;")
        self.log(f"❌ 连接失败：{err}")

    def _require_client(self) -> bool:
        if self.client is None:
            QMessageBox.warning(self, "未连接", "请先在左侧连接云端服务端！")
            return False
        self.touch_activity()
        return True

    def open_webui_browser(self) -> None:
        u = self.url_input.text().strip()
        if u.startswith("http"):
            open_path_in_os(u)

    def open_local_out_dir(self) -> None:
        target = self.paths.out_root if is_dir_writable(self.paths.out_root) else self.paths.fallback_out_root
        try:
            target.mkdir(parents=True, exist_ok=True)
            open_path_in_os(target)
            self.log(f"📂 已打开本地成片目录：{target}")
        except Exception as e:
            QMessageBox.warning(self, "打开目录失败", f"目录：{target}\n错误：{e}")

    def fetch_remote_log(self) -> None:
        if not self._require_client():
            return
        cli = self.client
        assert cli is not None
        w = CallableWorker(lambda: cli.logs(200))
        w.succeeded.connect(lambda txt: self.log(f"📥 云端日志：\n{txt}"))
        w.failed.connect(lambda e: self.log(f"❌ 拉取云端日志失败：{e}"))
        self._launch_worker(w)

    def unload_remote_vram(self) -> None:
        if not self._require_client():
            return
        cli = self.client
        assert cli is not None
        self.log("🧹 正在通知云端释放显存...")
        w = CallableWorker(cli.unload_vram)
        w.succeeded.connect(lambda r: self.log(f"🧹 {r.get('message', '显存已释放')}"))
        w.failed.connect(lambda e: self.log(f"❌ 释放失败：{e}"))
        self._launch_worker(w)

    def touch_activity(self) -> None:
        self.last_activity_ts = time.time()
        self.idle_triggered = False

    def _sync_remote_idle_timeout(self) -> None:
        if self.client is None:
            return
        mins = int(self.idle_combo.currentData() or 0)
        cli = self.client
        w = CallableWorker(lambda: cli.set_idle_timeout(mins))
        w.succeeded.connect(lambda r: r.get("message") and self.log(str(r["message"])))
        self._launch_worker(w)

    def _on_idle_setting_changed(self) -> None:
        self.touch_activity()
        self._save_settings()
        self._sync_remote_idle_timeout()

    def _on_idle_tick(self) -> None:
        mins = int(self.idle_combo.currentData() or 0)
        if self.client is None:
            self.idle_status_lbl.setText("⏳ 闲置倒计时：未连接实例")
            return
        if mins <= 0:
            self.idle_status_lbl.setText("⏸️ 已关闭闲置自动释放")
            return
        if self._active_task_worker is not None and self._active_task_worker.isRunning():
            self.last_activity_ts = time.time()
            self.idle_status_lbl.setText(f"🟢 任务运行中 · 重置为 {mins:02d}:00")
            return
        rem = max(0, int(mins * 60 - (time.time() - self.last_activity_ts)))
        mm, ss = divmod(rem, 60)
        self.idle_status_lbl.setText(f"⏱️ 闲置倒计时：{mm:02d}:{ss:02d} 后自动释放")
        if rem <= 0 and not self.idle_triggered:
            self.idle_triggered = True
            self.stop_remote_node(auto_triggered=True)

    def stop_remote_node(self, auto_triggered: bool = False) -> None:
        node = self.settings.active_node
        if node == "colab":
            self.log("🛑 正在释放 Colab 实例...")
            w = SubprocessStreamWorker(["stop_all"], app_dir=self.paths.app_dir, is_frozen=self.paths.is_frozen, bridge="colab")
            w.finished_ok.connect(lambda out: (self._disconnect_client(), self.conn_state_lbl.setText("⚪ 已释放 Colab 实例"), self.log(f"✅ {out}"), self.refresh_auth_status()))
            w.failed.connect(lambda e: self.log(f"❌ 释放失败：{e}"))
            self._launch_worker(w)
            return
        if self.client is not None:
            cli = self.client
            self.log("🛑 正在下发云端关机指令...")
            w = CallableWorker(cli.shutdown)
            w.succeeded.connect(lambda r: (self._disconnect_client(), self.conn_state_lbl.setText("⚪ 已下发远端关机指令（请确认网页端已停止计费）"), self.log(f"✅ {r.get('message', '')}")))
            w.failed.connect(lambda e: (self._disconnect_client(), self.log(f"⚠️ 关机反馈：{e}")))
            self._launch_worker(w)
            return
        if not auto_triggered and NODE_PROFILES[node].console_url:
            if QMessageBox.question(self, "打开控制台", f"当前未连接，是否打开 {NODE_PROFILES[node].display_name} 网页控制台手动停止？", QMessageBox.Yes | QMessageBox.No) == QMessageBox.Yes:
                open_path_in_os(NODE_PROFILES[node].console_url)

    # ------------------------------------------------------------------
    # Unified Async Task Execution + Progress + Cancel
    # ------------------------------------------------------------------
    def _set_task_busy(self, busy: bool, label: str = "空闲") -> None:
        for btn in (self.btn_gen_img, self.btn_gen_vid, self.btn_edge, self.btn_f5, self.btn_gsv, self.btn_indextts, self.btn_cosyvoice, self.btn_mux):
            btn.setEnabled(not busy)
        self.btn_cancel_task.setEnabled(busy)
        if not busy:
            self.global_progress_bar.setValue(0)
            self.global_progress_lbl.setText(label)
        else:
            self.global_progress_bar.setValue(3)
            self.global_progress_lbl.setText(label)

    def _on_progress_event(self, snap: dict) -> None:
        pct = int(snap.get("percent") or 0)
        detail = str(snap.get("detail") or "").strip()
        elapsed = snap.get("elapsed_sec")
        self.global_progress_bar.setValue(max(0, min(100, pct)))
        if detail:
            suffix = f" · {elapsed:.0f}s" if isinstance(elapsed, (int, float)) and elapsed > 0 else ""
            self.global_progress_lbl.setText(f"{detail}{suffix}")

    def cancel_active_task(self) -> None:
        if self._active_task_worker is not None and self._active_task_worker.isRunning():
            self._active_task_worker.cancel()
            self.btn_cancel_task.setEnabled(False)
            self.global_progress_lbl.setText("⏹ 正在向云端发送取消指令...")
            self.log("⏹ 已请求取消当前云端任务...")

    def _run_managed_task(self, title: str, fn, on_done) -> None:
        self._set_task_busy(True, title)
        w = TaskWorker(fn)
        self._active_task_worker = w
        w.progress_update.connect(self._on_progress_event)

        def _ok(res: TaskResult) -> None:
            self._active_task_worker = None
            self._set_task_busy(False, "✅ 上一个任务已完成")
            on_done(res)

        def _cancelled(msg: str) -> None:
            self._active_task_worker = None
            self._set_task_busy(False, "⏹ 任务已取消")
            self.log(f"⏹ {msg}")

        def _err(err: str) -> None:
            self._active_task_worker = None
            self._set_task_busy(False, "❌ 任务失败")
            self.log(f"❌ {err}")
            if self.client is not None:
                self.fetch_remote_log()

        w.succeeded.connect(_ok)
        w.cancelled.connect(_cancelled)
        w.failed.connect(_err)
        self._launch_worker(w)

    def run_generate_image(self) -> None:
        if not self._require_client():
            return
        prompt = self.img_prompt.toPlainText().strip()
        if not prompt:
            QMessageBox.warning(self, "提示", "请先输入画面提示词！")
            return
        cli = self.client
        assert cli is not None
        model_id = str(self.img_model.currentData() or "flux2_klein")
        neg = self.img_neg.text().strip()
        ratio = self.img_ratio.currentText()
        steps = int(self.img_steps.value())
        cfg = float(self.img_cfg.value())
        rand = bool(self.img_rand.isChecked())
        self.log(f"🎨 提交异步生图任务：{self.img_model.currentText()}...")

        def _exec(on_prog, cancel_ev):
            return cli.generate_image(
                prompt=prompt, model=model_id, ratio=ratio, neg_prompt=neg,
                steps=steps, cfg_scale=cfg, randomize_seed=rand,
                dest_dir=self.paths.img_dir, fallback_dir=self.paths.fallback_out_root,
                on_progress=on_prog, cancel_event=cancel_ev,
            )

        def _done(res: TaskResult) -> None:
            self.log(res.log)
            if res.local_path and res.local_path.exists():
                self.last_img_path = res.local_path
                pix = QPixmap(str(res.local_path)).scaled(self.img_preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
                self.img_preview.setPixmap(pix)
                self.refresh_history_list()
                self.log(f"💾 已保存到本机：{res.local_path}")

        self._run_managed_task("正在云端生成图片...", _exec, _done)

    def send_image_to_i2v(self) -> None:
        if not self.last_img_path or not self.last_img_path.exists():
            QMessageBox.information(self, "提示", "请先生成一张图片！")
            return
        idx = self.vid_model.findData("ltx_i2v")
        if idx >= 0:
            self.vid_model.setCurrentIndex(idx)
        self.vid_init_path.setText(str(self.last_img_path))
        self.tabs.setCurrentIndex(1)

    def run_generate_video(self) -> None:
        if not self._require_client():
            return
        prompt = self.vid_prompt.toPlainText().strip()
        if not prompt:
            QMessageBox.warning(self, "提示", "请先输入视频提示词！")
            return
        vid_id = str(self.vid_model.currentData() or "wan21")
        init_p = self.vid_init_path.text().strip()
        if vid_id == "ltx_i2v" and (not init_p or not os.path.isfile(init_p)):
            QMessageBox.warning(self, "提示", "图生视频 (I2V) 请先选择首帧图片！")
            return
        cli = self.client
        assert cli is not None
        res_lbl = self.vid_res.currentText()
        neg = self.vid_neg.text().strip()
        frames = int(self.vid_frames.value())
        steps = int(self.vid_steps.value())
        cfg = float(self.vid_cfg.value())
        fps = int(self.vid_fps.value())
        self.log(f"🎬 提交异步视频任务：{self.vid_model.currentText()}...")

        def _exec(on_prog, cancel_ev):
            return cli.generate_video(
                prompt=prompt, model=vid_id, resolution=res_lbl, neg_prompt=neg,
                init_image_path=init_p, num_frames=frames, steps=steps, cfg_scale=cfg, fps=fps,
                dest_dir=self.paths.vid_dir, fallback_dir=self.paths.fallback_out_root,
                on_progress=on_prog, cancel_event=cancel_ev,
            )

        def _done(res: TaskResult) -> None:
            self.log(res.log)
            if res.local_path and res.local_path.exists():
                self.last_vid_path = res.local_path
                self.vid_out_lbl.setText(f"✅ 已保存至本机：{res.local_path}")
                self.btn_play_vid.setEnabled(True)
                self.btn_send_vid_mux.setEnabled(True)
                self.refresh_history_list()

        self._run_managed_task("正在云端生成视频...", _exec, _done)

    def send_video_to_mux(self) -> None:
        if self.last_vid_path and self.last_vid_path.exists():
            self.mux_vid_path.setText(str(self.last_vid_path))
            self.tabs.setCurrentIndex(3)

    def run_audio_engine(self, engine: str) -> None:
        if not self._require_client():
            return
        cli = self.client
        assert cli is not None
        if engine == "edge":
            txt = self.edge_text.toPlainText().strip()
            if not txt:
                return
            params = {"text": txt, "voice": self.edge_voice.currentText(), "rate_pct": int(self.edge_rate.value()), "pitch_hz": 0}
        elif engine == "f5":
            ref, gen = self.f5_ref_path.text().strip(), self.f5_gen_text.toPlainText().strip()
            if not os.path.isfile(ref) or not gen:
                QMessageBox.warning(self, "提示", "请先选择参考音频并输入合成台词！")
                return
            params = {"ref_audio_path": ref, "ref_text": self.f5_ref_text.text().strip(), "gen_text": gen}
        elif engine == "gpt_sovits":
            ref, gen = self.gsv_ref_path.text().strip(), self.gsv_gen_text.toPlainText().strip()
            if not os.path.isfile(ref) or not gen:
                QMessageBox.warning(self, "提示", "请先选择参考音频并输入合成台词！")
                return
            params = {
                "ref_audio_path": ref,
                "prompt_text": self.gsv_prompt_text.text().strip(),
                "prompt_lang": self.gsv_prompt_lang.currentText(),
                "gen_text": gen,
                "text_lang": self.gsv_text_lang.currentText(),
            }
        elif engine == "indextts2":
            ref, gen = self.idx_ref_path.text().strip(), self.idx_gen_text.toPlainText().strip()
            if not os.path.isfile(ref) or not gen:
                QMessageBox.warning(self, "提示", "请先选择参考音频并输入合成台词！")
                return
            params = {"ref_audio_path": ref, "gen_text": gen, "emo_text": self.idx_emo_text.text().strip()}
        else:
            ref, gen = self.cv_ref_path.text().strip(), self.cv_gen_text.toPlainText().strip()
            if not os.path.isfile(ref) or not gen:
                QMessageBox.warning(self, "提示", "请先选择参考音频并输入合成台词！")
                return
            params = {
                "ref_audio_path": ref,
                "prompt_text": self.cv_prompt_text.text().strip(),
                "gen_text": gen,
                "instruct_text": self.cv_instruct_text.text().strip(),
                "speed": float(self.cv_speed.value()),
            }
        self.log(f"🎙️ 提交语音任务 ({engine})...")

        def _exec(on_prog, cancel_ev):
            return cli.generate_audio(
                engine=engine, params=params,
                dest_dir=self.paths.aud_dir, fallback_dir=self.paths.fallback_out_root,
                on_progress=on_prog, cancel_event=cancel_ev,
            )

        def _done(res: TaskResult) -> None:
            self.log(res.log)
            if res.local_path and res.local_path.exists():
                self.last_aud_path = res.local_path
                self.aud_out_lbl.setText(f"✅ 已保存至本机：{res.local_path}")
                self.btn_play_aud.setEnabled(True)
                self.btn_send_aud_mux.setEnabled(True)
                self.refresh_history_list()

        self._run_managed_task(f"正在生成语音 ({engine})...", _exec, _done)

    def send_audio_to_mux(self) -> None:
        if self.last_aud_path and self.last_aud_path.exists():
            self.mux_voice_path.setText(str(self.last_aud_path))
            self.tabs.setCurrentIndex(3)

    def run_mux_av(self) -> None:
        if not self._require_client():
            return
        vp, ap, bp = self.mux_vid_path.text().strip(), self.mux_voice_path.text().strip(), self.mux_bgm_path.text().strip()
        if not os.path.isfile(vp):
            QMessageBox.warning(self, "提示", "请选择有效的视频文件！")
            return
        if not os.path.isfile(ap) and not os.path.isfile(bp):
            QMessageBox.warning(self, "提示", "请至少选择一条人声配音或背景音乐！")
            return
        cli = self.client
        assert cli is not None
        vvol, bvol, loop_v = float(self.mux_vvol.value()), float(self.mux_bvol.value()), bool(self.mux_loop.isChecked())
        self.log("🎞️ 提交音视频合成任务...")

        def _exec(on_prog, cancel_ev):
            return cli.mux_av(
                video_path=vp, voice_path=ap, bgm_path=bp,
                voice_vol=vvol, bgm_vol=bvol, loop_video_to_audio=loop_v,
                dest_dir=self.paths.mux_dir, fallback_dir=self.paths.fallback_out_root,
                on_progress=on_prog, cancel_event=cancel_ev,
            )

        def _done(res: TaskResult) -> None:
            self.log(res.log)
            if res.local_path and res.local_path.exists():
                self.last_mux_path = res.local_path
                self.mux_out_lbl.setText(f"✅ 有声成品已保存：{res.local_path}")
                self.btn_play_mux.setEnabled(True)
                self.refresh_history_list()

        self._run_managed_task("正在云端合成有声 MP4...", _exec, _done)

    # ------------------------------------------------------------------
    # History, Colab & Kaggle Bridge Integration
    # ------------------------------------------------------------------
    def refresh_history_list(self) -> None:
        self.hist_list.clear()
        dirs = [self.paths.img_dir, self.paths.vid_dir, self.paths.aud_dir, self.paths.mux_dir, self.paths.fallback_out_root]
        for p in list_recent_outputs(dirs, limit=40):
            item = QListWidgetItem(f"[{p.parent.name}] {p.name}")
            item.setData(Qt.UserRole, str(p))
            self.hist_list.addItem(item)

    def _on_hist_double_click(self, item: QListWidgetItem) -> None:
        p = item.data(Qt.UserRole)
        if p and os.path.exists(p):
            open_path_in_os(Path(p))

    def _launch_worker(self, worker: QThread) -> None:
        self.active_workers.append(worker)
        worker.finished.connect(lambda: self.active_workers.remove(worker) if worker in self.active_workers else None)
        worker.start()

    def closeEvent(self, event) -> None:
        self._ms_listen_token += 1
        if self._active_task_worker is not None:
            self._active_task_worker.cancel()
        self._disconnect_client()
        for w in list(self.active_workers):
            if w.isRunning():
                w.quit()
                w.wait(1200)
        super().closeEvent(event)

    # --- Colab Bridge ---
    def _run_bridge_json(self, bridge: str, args: List[str]) -> dict:
        res = subprocess.run(
            build_bridge_cmd(bridge, args, self.paths.app_dir, is_frozen=self.paths.is_frozen),
            capture_output=True, text=True, encoding="utf-8", **SUBPROC_KWARGS,
        )
        if res.returncode != 0 and not res.stdout.strip():
            raise RuntimeError((res.stderr or f"退出码 {res.returncode}").strip())
        return json.loads(res.stdout.strip().splitlines()[-1])

    def refresh_auth_status(self) -> None:
        w = CallableWorker(lambda: self._run_bridge_json("colab", ["auth_status"]))
        w.succeeded.connect(self._on_auth_status_ok)
        w.failed.connect(lambda e: self.auth_status_lbl.setText(f"⚠️ 检测失败: {e}"))
        self._launch_worker(w)

    def _on_auth_status_ok(self, data: dict) -> None:
        if data.get("logged_in"):
            self.auth_status_lbl.setText(
                f"🟢 {data.get('email') or '已授权'}\nCU 余额: {data.get('paid_balance', 0.0):.2f} ｜ 活跃实例: {data.get('active_assignments', 0)}"
            )
        else:
            self.auth_status_lbl.setText("⚪ 尚未绑定 Google 账号，请点击「绑定 / 换号」")

    def start_oauth_bind(self) -> None:
        w = CallableWorker(lambda: self._run_bridge_json("colab", ["list_accounts"]))
        w.succeeded.connect(self._choose_or_bind_account)
        w.failed.connect(lambda _e: self._begin_new_oauth_flow())
        self._launch_worker(w)

    def _choose_or_bind_account(self, data: dict) -> None:
        accounts = data.get("accounts") or []
        current = (data.get("current") or "").strip()
        if not accounts:
            self._begin_new_oauth_flow()
            return
        add_opt = "➕ 授权并绑定新的 Google 账号..."
        logout_opt = "🚪 退出当前 Google 账号"
        choices = [f"{a}  (当前)" if a.lower() == current.lower() else a for a in accounts] + [add_opt, logout_opt]
        picked, ok = QInputDialog.getItem(self, "Google 账号切换", "选择已保存账号秒切或添加新账号：", choices, 0, False)
        if not ok or not picked:
            return
        if picked == logout_opt:
            w = SubprocessStreamWorker(["logout"], app_dir=self.paths.app_dir, is_frozen=self.paths.is_frozen, bridge="colab")
            w.finished_ok.connect(lambda _: (self.log("🚪 已退出 Google 账号"), self.refresh_auth_status()))
            self._launch_worker(w)
        elif picked == add_opt:
            self._begin_new_oauth_flow()
        else:
            email = picked.replace("  (当前)", "").strip()
            w = SubprocessStreamWorker(["switch_account", email], app_dir=self.paths.app_dir, is_frozen=self.paths.is_frozen, bridge="colab")
            w.finished_ok.connect(lambda _: (self.log(f"✅ 已切换至 {email}"), self.refresh_auth_status()))
            w.failed.connect(lambda e: QMessageBox.warning(self, "切换失败", e))
            self._launch_worker(w)

    def _begin_new_oauth_flow(self) -> None:
        w = CallableWorker(lambda: self._run_bridge_json("colab", ["auth_url"])["url"])
        w.succeeded.connect(self._prompt_oauth_code)
        w.failed.connect(lambda e: QMessageBox.warning(self, "授权失败", e))
        self._launch_worker(w)

    def _prompt_oauth_code(self, url: str) -> None:
        open_path_in_os(url)
        code, ok = QInputDialog.getText(self, "Google 账号授权", "已在浏览器打开授权页，请粘贴授权码：")
        if ok and code.strip():
            w = SubprocessStreamWorker(["auth_code", code.strip()], app_dir=self.paths.app_dir, is_frozen=self.paths.is_frozen, bridge="colab")
            w.finished_ok.connect(lambda _: (self.log("✅ Google 账号绑定成功"), self.refresh_auth_status()))
            w.failed.connect(lambda e: QMessageBox.warning(self, "绑定失败", e))
            self._launch_worker(w)

    def start_wake_t4(self) -> None:
        self.btn_wake_t4.setEnabled(False)
        self._prepare_waiting_for_url("Google Colab T4")
        self.log("🚀 开始免网页唤醒 Colab T4 并部署 v2 引擎...")
        w = SubprocessStreamWorker(
            ["wake_t4", "--app-py", str(self.paths.resolve_asset("easycolab_t4_app.py"))],
            app_dir=self.paths.app_dir, is_frozen=self.paths.is_frozen, bridge="colab",
        )
        w.log_line.connect(self.log)
        w.finished_ok.connect(self._on_wake_url_ok)
        w.failed.connect(lambda e: (self.btn_wake_t4.setEnabled(True), self.log(f"❌ 唤醒失败：{e}")))
        self._launch_worker(w)

    # --- Kaggle Bridge ---
    def open_kaggle_web(self) -> None:
        url = (self.kaggle_nb_input.text().strip() or DEFAULT_KAGGLE_NB_URL).strip()
        self.settings.kaggle_nb_url = url
        self._save_settings()
        open_path_in_os(url)

    def _extract_kaggle_username(self) -> str:
        m = re.search(r"kaggle\.com/code/([^/]+)/", self.kaggle_nb_input.text().strip())
        return m.group(1).strip() if m else ""

    def refresh_kaggle_status(self) -> None:
        w = CallableWorker(lambda: self._run_bridge_json("kaggle", ["status"]))
        w.succeeded.connect(self._on_kaggle_status_ok)
        w.failed.connect(lambda e: self.kaggle_auth_lbl.setText(f"ℹ️ 网页端可直接启动 ({e})"))
        self._launch_worker(w)

    def _on_kaggle_status_ok(self, data: dict) -> None:
        if data.get("configured"):
            uname = data.get("username") or "已配置"
            rem, tot = data.get("gpu_remaining_hours"), data.get("gpu_total_hours")
            txt = f"🟢 {uname} ｜ 剩余 GPU {rem:.1f}h / {tot:.0f}h" if (rem is not None and tot) else f"🟢 已绑定 Kaggle API ({uname})"
            self.kaggle_auth_lbl.setText(txt)
            self.kaggle_auth_lbl.setStyleSheet("color: #22c55e; font-size: 12px;")

    def start_wake_kaggle(self) -> None:
        self.btn_wake_kaggle.setEnabled(False)
        self._prepare_waiting_for_url("Kaggle T4×2")
        args = ["wake_kaggle", "--app-py", str(self.paths.resolve_asset("easycolab_t4_app.py")), "--mode", "interactive"]
        uname = self._extract_kaggle_username()
        if uname:
            args += ["--username", uname]
        w = SubprocessStreamWorker(args, app_dir=self.paths.app_dir, is_frozen=self.paths.is_frozen, bridge="kaggle")
        w.log_line.connect(self.log)
        w.open_url.connect(open_path_in_os)
        w.finished_ok.connect(self._on_wake_url_ok)
        w.failed.connect(lambda e: (self.btn_wake_kaggle.setEnabled(True), self.log(f"❌ Kaggle 唤醒失败：{e}")))
        self._launch_worker(w)

    def cleanup_kaggle_queued(self) -> None:
        self.btn_cleanup_kaggle.setEnabled(False)
        uname = self._extract_kaggle_username()
        args = ["cleanup_queued"] + (["--username", uname] if uname else [])
        w = CallableWorker(lambda: self._run_bridge_json("kaggle", args))
        w.succeeded.connect(lambda d: (self.btn_cleanup_kaggle.setEnabled(True), self.log(f"🧹 清理结果：{d}")))
        w.failed.connect(lambda e: (self.btn_cleanup_kaggle.setEnabled(True), self.log(f"❌ 清理异常：{e}")))
        self._launch_worker(w)

    def bind_kaggle_token(self) -> None:
        tok, ok = QInputDialog.getText(self, "绑定 Kaggle API Token", "粘贴新版 KGAT_ 令牌（留空则选择旧版 kaggle.json）：")
        if not ok:
            return
        tok = tok.strip()
        if tok:
            uname = self._extract_kaggle_username()
            if not uname:
                u_in, ok_u = QInputDialog.getText(self, "Kaggle 用户名", "请输入您的 Kaggle 用户名：")
                if ok_u and u_in.strip():
                    uname = u_in.strip()
            args = ["save_api_token", "--token", tok] + (["--username", uname] if uname else [])
        else:
            path, _ = QFileDialog.getOpenFileName(self, "选择 kaggle.json", str(Path.home()), "JSON (*.json)")
            if not path:
                return
            args = ["save_token", "--json-file", path]
        w = CallableWorker(lambda: self._run_bridge_json("kaggle", args))
        w.succeeded.connect(lambda d: (self.log(f"✅ Kaggle 凭据保存：{d}"), self.refresh_kaggle_status()))
        w.failed.connect(lambda e: QMessageBox.warning(self, "绑定失败", e))
        self._launch_worker(w)

    def _on_wake_url_ok(self, url: str) -> None:
        self.btn_wake_t4.setEnabled(True)
        self.btn_wake_kaggle.setEnabled(True)
        if url.startswith("http"):
            self.url_input.setText(url)
            self._save_settings()
            self.log(f"✅ 云端公网地址已回传，默认自动静默直连：{url}")
            self.connect_server(auto_retry=True)


def run_desktop_app(argv: Optional[List[str]] = None) -> int:
    app = QApplication(sys.argv if argv is None else argv)
    win = EasyColabT4Desktop()
    win.show()
    return app.exec()
