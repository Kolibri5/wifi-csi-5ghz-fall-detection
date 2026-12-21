"""Enhanced ``csi-live`` launcher with Queue Mode, Free-Roam Mode, and USB Camera Preview.

Keeps ``src/fall_detection/apps/live`` 100% untouched by subclassing ``LiveWindow``
and attaching a collapsible evaluation dock alongside the live CSI score plot and
heatmaps. Strictly observer-only: ground-truth queue labels never touch the Rust
detector; ``eval_trials.csv`` and ``freeroam_events.csv`` are derived solely from
the detector's published ``predictions.jsonl``.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from collections import deque
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.append(str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from experiments.camera_stream import LiveCameraRecorder
except ImportError:
    LiveCameraRecorder = None
from experiments.eval_engine import (
    FreeRoamTracker,
    PredictionLog,
    QueueItem,
    TrialEvaluator,
    TrialResult,
    load_queue,
    sanitize_subject,
    save_queue,
    summarize_results,
)
from fall_detection.apps.common.qt import QtUnavailableError, qt_application
from fall_detection.apps.live import app as live_app
from fall_detection.apps.live.detection import (
    build_config,
    inference_problem,
    new_backend,
    run_headless,
)
from fall_detection.apps.live.window import LiveWindow
from fall_detection.radio.live import LiveRadio

DEFAULT_BUNDLE = ROOT / "artifacts/live_bundle_attention_gru"
DEFAULT_QUEUE = ROOT / "experiments/queues/live_test_60.json"

_ALERT_IDLE_STYLE = (
    "background: #14532d; color: #dcfce7; border: 1px solid #22c55e; "
    "border-radius: 6px; padding: 6px 12px; font-weight: 700; font-size: 14px;"
)
_ALERT_WAIT_STYLE = (
    "background: #1e293b; color: #cbd5e1; border: 1px solid #475569; "
    "border-radius: 6px; padding: 6px 12px; font-weight: 600; font-size: 14px;"
)
_ALERT_FALL_STYLE = (
    "background: #991b1b; color: #ffffff; border: 2px solid #f87171; "
    "border-radius: 6px; padding: 6px 12px; font-weight: 800; font-size: 16px;"
)
_CAL_WARN_STYLE = (
    "background: #78350f; color: #fef3c7; border-radius: 4px; "
    "padding: 4px 8px; font-size: 12px;"
)
_CAL_OK_STYLE = (
    "background: #064e3b; color: #d1fae5; border-radius: 4px; "
    "padding: 4px 8px; font-size: 12px;"
)
_PHASE_COLORS = {
    "countdown": ("#b98119", "#fef3c7", "#f59e0b"),
    "action": ("#16865d", "#dcfce7", "#22c55e"),
    "recovery": ("#3375bc", "#dbeafe", "#60a5fa"),
    "idle": ("#334155", "#cbd5e1", "#475569"),
}
_RX_PILL_STYLES = {
    "ONLINE": (
        "background: #14532d; color: #bbf7d0; border: 1px solid #22c55e; "
        "border-radius: 4px; padding: 3px 8px; font-weight: 600; font-size: 12px;"
    ),
    "LOW": (
        "background: #78350f; color: #fef3c7; border: 1px solid #f59e0b; "
        "border-radius: 4px; padding: 3px 8px; font-weight: 600; font-size: 12px;"
    ),
    "OFFLINE": (
        "background: #7f1d1d; color: #fecaca; border: 1px solid #ef4444; "
        "border-radius: 4px; padding: 3px 8px; font-weight: 700; font-size: 12px;"
    ),
    "WAIT": (
        "background: #1e293b; color: #cbd5e1; border: 1px solid #475569; "
        "border-radius: 4px; padding: 3px 8px; font-weight: 600; font-size: 12px;"
    ),
}


_ACTIVITY_CHOICES = (
    "walk_to_stand",
    "stand_to_walk",
    "walk_to_sit",
    "stand_to_sit",
    "sit_to_walk",
    "sit_to_stand",
    "sit_to_fall",
    "walk_to_fall",
    "stand_to_fall",
    "custom",
)
_EQUIPMENT_CHOICES = ("none", "chair", "chair_and_mattress", "mattress")
_RX_COLORS = ("#38bdf8", "#22c55e", "#f59e0b", "#f43f5e")
_TONE_SLICE = slice(2, 243)  # interior subcarriers (excluding band edges)
_SAMPLE_TONES = (10, 40, 70, 100, 145, 175, 205, 235)


def _format_mmss(seconds: float, *, tenths: bool = False) -> str:
    s = max(0.0, float(seconds))
    mins, rem = divmod(s, 60.0)
    if tenths:
        return f"{int(mins):02d}:{rem:04.1f}"
    return f"{int(mins):02d}:{int(rem):02d}"


class QueueItemDialog(QtWidgets.QDialog):
    """Modal editor dialog for adding or editing one queue trial item."""

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        item: QueueItem | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Edit Queue Item" if item else "Add Queue Item")
        self.setMinimumWidth(420)
        form = QtWidgets.QFormLayout(self)

        self.name_edit = QtWidgets.QLineEdit(item.name if item else "")
        self.name_edit.setPlaceholderText("e.g. walk_to_fall (front #3)")

        self.activity_combo = QtWidgets.QComboBox()
        self.activity_combo.setEditable(True)
        self.activity_combo.addItems(_ACTIVITY_CHOICES)
        if item:
            self.activity_combo.setCurrentText(item.activity_label)

        self.true_combo = QtWidgets.QComboBox()
        self.true_combo.addItem("Non-Fall", "non_fall")
        self.true_combo.addItem("Fall", "fall")
        if item and item.is_fall:
            self.true_combo.setCurrentIndex(1)

        self.equip_combo = QtWidgets.QComboBox()
        self.equip_combo.setEditable(True)
        self.equip_combo.addItems(_EQUIPMENT_CHOICES)
        if item:
            self.equip_combo.setCurrentText(item.equipment)

        self.instr_edit = QtWidgets.QLineEdit(item.instruction if item else "")
        self.instr_edit.setPlaceholderText("Optional performer instructions...")

        form.addRow("Name:", self.name_edit)
        form.addRow("Activity label:", self.activity_combo)
        form.addRow("True label:", self.true_combo)
        form.addRow("Equipment:", self.equip_combo)
        form.addRow("Instruction:", self.instr_edit)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _on_accept(self) -> None:
        if not self.name_edit.text().strip():
            self.name_edit.setText(
                self.activity_combo.currentText().strip() or "custom"
            )
        self.accept()

    def build_item(self, item_id: int) -> QueueItem:
        return QueueItem(
            id=item_id,
            name=self.name_edit.text().strip(),
            activity_label=self.activity_combo.currentText().strip() or "custom",
            true_label=str(self.true_combo.currentData()),
            equipment=self.equip_combo.currentText().strip() or "none",
            instruction=self.instr_edit.text().strip(),
        )


def build_eval_parser() -> argparse.ArgumentParser:
    """Extend ``csi-live`` parser with thesis defaults, queue, and camera flags."""
    cli = live_app.parser()
    cli.prog = "live_eval"
    cli.set_defaults(
        backend="cpu",
        model_root=DEFAULT_BUNDLE,
        models=["pcspec_gru-6s"],
    )
    eval_group = cli.add_argument_group("live evaluation & camera")
    eval_group.add_argument(
        "--live-view",
        action="store_true",
        help="start in live CSI dashboard mode without loading a fall model",
    )
    eval_group.add_argument(
        "--queue",
        type=Path,
        default=DEFAULT_QUEUE,
        help="JSON scenario queue file (default: 60-trial balanced thesis queue)",
    )
    eval_group.add_argument(
        "--no-queue",
        action="store_true",
        help="open the evaluation dock on the Free-Roam tab (normal roaming mode)",
    )
    eval_group.add_argument(
        "--camera",
        metavar="SOURCE",
        help="optional synchronized camera stream, e.g. http://127.0.0.1:4747/video, /dev/video0, or test:",
    )
    eval_group.add_argument(
        "--countdown-seconds",
        type=float,
        default=5.0,
        help="ready-up countdown before Calibration or Queue trial starts (default: 5.0)",
    )
    eval_group.add_argument(
        "--action-seconds",
        type=float,
        default=8.0,
        help="timed Queue action phase before auto-stop into recovery; 0 = manual stop (default: 8.0)",
    )
    eval_group.add_argument(
        "--cal-action-seconds",
        type=float,
        default=6.0,
        help="timed Calibration movement phase before auto-stop into recovery; 0 = manual stop (default: 6.0)",
    )
    eval_group.add_argument(
        "--debounce-hops",
        type=int,
        default=4,
        help="consecutive >= threshold hops for k-hop debounced detection (default: 4)",
    )
    eval_group.add_argument(
        "--subject",
        default="",
        help="subject/participant name for this recording (also organizes output folder)",
    )
    eval_group.add_argument(
        "--subject-group",
        choices=["unseen", "returning", "unknown"],
        default="unseen",
        help="subject group for thesis evaluation: unseen, returning, or unknown",
    )
    return cli


class EvalLiveWindow(LiveWindow):
    """``LiveWindow`` extended with Trial Queue Mode, Free-Roam, and USB camera preview."""

    def __init__(
        self,
        args: argparse.Namespace,
        *,
        radio_factory: Any = LiveRadio,
        backend_factory: Any = new_backend,
        build_config_fn: Any = build_config,
        inference_problem_text: str | None = None,
        source_text: str = "",
        camera_recorder: LiveCameraRecorder | None = None,
    ) -> None:
        self._last_backend_config: dict[str, Any] = {}

        def wrapped_backend_factory(cfg: dict[str, Any]) -> Any:
            self._last_backend_config = dict(cfg)
            return backend_factory(cfg)

        super().__init__(
            args,
            radio_factory=radio_factory,
            backend_factory=wrapped_backend_factory,
            build_config=build_config_fn,
            inference_problem=inference_problem_text,
            source_text=source_text,
        )
        self.window.setWindowTitle("CSI live · Thesis Evaluation")
        self.window.resize(1580, 960)

        queue_meta, items = load_queue(args.queue)
        self.queue_path = Path(args.queue)
        self.queue_meta = dict(queue_meta)
        self.queue_title = str(queue_meta.get("title", "Evaluation Queue"))
        self.items: list[QueueItem] = items
        self.selected_idx = 0
        self._item_index_by_id = {item.id: i for i, item in enumerate(items)}

        action_seconds = max(0.0, float(getattr(args, "action_seconds", 8.0)))
        self.evaluator = TrialEvaluator(
            countdown_seconds=args.countdown_seconds,
            action_seconds=action_seconds,
            auto_stop_action=action_seconds > 0,
            debounce_hops=args.debounce_hops,
        )
        self.evaluator.set_subject(
            getattr(args, "subject", ""), getattr(args, "subject_group", "unseen")
        )
        self.freeroam = FreeRoamTracker(debounce_hops=args.debounce_hops)
        self.pred_log: PredictionLog | None = None
        self.camera = camera_recorder
        self._last_cam_seq = -1

        self._cal_countdown_seconds = max(0.0, float(args.countdown_seconds))
        self._cal_action_seconds = max(
            0.0, float(getattr(args, "cal_action_seconds", 6.0))
        )
        self._cal_countdown_end_ns: int | None = None
        self._cal_countdown_total_ns: int = 0
        self._cal_countdown_gen: int = 0
        self._cal_action_start_ns: int | None = None

        self._rx_rate_history: deque[tuple[float, tuple[int, int, int, int]]] = deque()
        self._rx_prev_counts: list[int] | None = None
        self._rx_last_seen: list[float] = [0.0, 0.0, 0.0, 0.0]
        self._started_monotonic: float = time.monotonic()
        self._last_phase_style: str | None = None

        self._install_alert_banner()
        self._install_calibration_enhancements()
        self._upgrade_detection_plots()
        self._build_eval_dock(start_freeroam=bool(args.no_queue))
        self._add_eval_toolbar_button()
        self._update_window_title()
        if self.freeroam.active:
            t_str = _format_mmss(self.freeroam.elapsed_ns / 1e9)
            k4_cnt = self.freeroam.stats()["episodes_k4"]
            if self.freeroam.quiet_active:
                self._set_phase_bar(
                    "recovery",
                    1.0,
                    f"FREE-ROAM · QUIET/EMPTY · {t_str} · k4 alarms: {k4_cnt}",
                )
            else:
                self._set_phase_bar(
                    "action",
                    1.0,
                    f"FREE-ROAM · ROAMING · {t_str} · k4 alarms: {k4_cnt}",
                )
            return

        self._set_phase_bar("idle", 0.0, "Idle — ready for Calibration or Trial Queue")
        if self.camera is not None:
            self.camera.start()
        self._refresh_queue_ui(clock_ns=0, generation=0)
        self._refresh_freeroam_ui()

    def _update_window_title(self) -> None:
        subj = self.evaluator.subject
        grp = self.evaluator.subject_group
        if subj:
            self.window.setWindowTitle(f"CSI live · Thesis Evaluation — {subj} ({grp})")
        else:
            self.window.setWindowTitle("CSI live · Thesis Evaluation")

    def _install_alert_banner(self) -> None:
        self.alert_banner = QtWidgets.QLabel("Detector standby")
        self.alert_banner.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.alert_banner.setStyleSheet(_ALERT_WAIT_STYLE)

        self.rx_status_widget = QtWidgets.QWidget()
        rx_layout = QtWidgets.QHBoxLayout(self.rx_status_widget)
        rx_layout.setContentsMargins(0, 2, 0, 2)
        rx_layout.setSpacing(6)
        self.gw_pill = QtWidgets.QLabel("GW: standby")
        self.gw_pill.setStyleSheet(_RX_PILL_STYLES["WAIT"])
        rx_layout.addWidget(self.gw_pill)
        self.rx_pills = [QtWidgets.QLabel(f"● rx-{i + 1}: WAIT") for i in range(4)]
        for pill in self.rx_pills:
            pill.setStyleSheet(_RX_PILL_STYLES["WAIT"])
            rx_layout.addWidget(pill)
        self.rx_online_summary = QtWidgets.QLabel("RX: 0/4 online")
        self.rx_online_summary.setStyleSheet(
            "color: #cbd5e1; font-weight: 700; font-size: 12px; padding-left: 4px;"
        )
        rx_layout.addWidget(self.rx_online_summary)
        rx_layout.addStretch(1)

        self.phase_bar = QtWidgets.QProgressBar()
        self.phase_bar.setRange(0, 1000)
        self.phase_bar.setValue(0)
        self.phase_bar.setFixedHeight(30)
        self.phase_bar.setTextVisible(True)
        self.phase_bar.setFormat("Idle — ready for Calibration or Trial Queue")

        det_layout = self.detection.widget.layout()
        if det_layout is not None:
            det_layout.insertWidget(0, self.alert_banner)
            det_layout.insertWidget(1, self.rx_status_widget)
            det_layout.insertWidget(2, self.phase_bar)

    def _install_calibration_enhancements(self) -> None:
        try:
            self.detection.mark_button.clicked.disconnect(self.detection._mark_movement)
        except (RuntimeError, TypeError):
            pass
        try:
            self.detection.discard_button.clicked.disconnect(
                self.detection._discard_movement
            )
        except (RuntimeError, TypeError):
            pass
        self.detection.mark_button.clicked.connect(self._on_calibration_mark_clicked)
        self.detection.discard_button.clicked.connect(
            self._on_calibration_discard_clicked
        )

        cal_label = (
            f"Auto-stop ({self._cal_action_seconds:g}s)"
            if self._cal_action_seconds > 0
            else "Auto-stop"
        )
        self.cal_auto_stop_chk = QtWidgets.QCheckBox(cal_label)
        self.cal_auto_stop_chk.setChecked(self._cal_action_seconds > 0)
        self.cal_auto_stop_chk.setToolTip(
            "Automatically finish each calibration movement after the action timer so you can calibrate hands-free"
        )
        det_layout = self.detection.widget.layout()
        if det_layout is not None:
            for i in range(det_layout.count()):
                child_layout = det_layout.itemAt(i).layout()
                if (
                    child_layout is not None
                    and child_layout.indexOf(self.detection.mark_button) >= 0
                ):
                    idx_status = child_layout.indexOf(self.detection.calibration_status)
                    if idx_status >= 0:
                        child_layout.insertWidget(idx_status, self.cal_auto_stop_chk)
                    else:
                        child_layout.addWidget(self.cal_auto_stop_chk)
                    break

    def _install_threshold_line(self, pos: float) -> None:
        self.threshold_line = pg.InfiniteLine(
            pos=pos,
            angle=0,
            pen=pg.mkPen("#f59e0b", width=2, style=QtCore.Qt.PenStyle.DashLine),
            label="τ={value:.3f}",
            labelOpts={
                "position": 0.96,
                "color": "#fbbf24",
                "fill": (15, 23, 42, 180),
            },
        )
        self.detection.plot.addItem(self.threshold_line)

    def _upgrade_detection_plots(self) -> None:
        # Compact the single-row metrics table so graphs use the full space.
        self.detection.table.setMaximumHeight(68)

        # Add horizontal threshold line to the fall-score plot.
        self._install_threshold_line(float(self.args.threshold))

        # Replace default cluttering heatmaps with a crisp 10s CSI amplitude line plot.
        self._heatmap_panel = self.detection.images.parentWidget()
        splitter = next(
            iter(self.detection.widget.findChildren(QtWidgets.QSplitter)), None
        )
        if self._heatmap_panel is not None:
            self._heatmap_panel.setVisible(False)

        self.csi_panel = QtWidgets.QWidget()
        csi_layout = QtWidgets.QVBoxLayout(self.csi_panel)
        csi_layout.setContentsMargins(0, 2, 0, 0)
        csi_layout.setSpacing(4)

        top_bar = QtWidgets.QHBoxLayout()
        top_bar.addWidget(QtWidgets.QLabel("CSI Amplitude Stream:"))
        self.csi_mode_combo = QtWidgets.QComboBox()
        self.csi_mode_combo.addItem("All 4 receivers (mean |H|)", ("all", 0))
        for rx_idx in range(4):
            self.csi_mode_combo.addItem(
                f"rx-{rx_idx + 1} (8 subcarriers)", ("rx", rx_idx)
            )
        self.csi_mode_combo.currentIndexChanged.connect(self._on_csi_mode_changed)
        top_bar.addWidget(self.csi_mode_combo)
        self.csi_stream_info = QtWidgets.QLabel(
            "10 s live |H| timeline · breaks = normal TDMA backhaul upload gaps"
        )
        self.csi_stream_info.setStyleSheet("color: #94a3b8; font-size: 12px;")
        top_bar.addWidget(self.csi_stream_info, 1)
        csi_layout.addLayout(top_bar)

        self.csi_plot = pg.PlotWidget(title="Live CSI Magnitude |H| (last 10 s)")
        self.csi_plot.setXRange(-10.0, 0.0, padding=0.01)
        self.csi_plot.setLabel("left", "|H| magnitude")
        self.csi_plot.setLabel("bottom", "Time before latest packet", units="s")
        self.csi_plot.showGrid(x=True, y=True, alpha=0.2)
        self._csi_legend = self.csi_plot.addLegend(colCount=4)
        csi_layout.addWidget(self.csi_plot, 1)

        self._csi_curves_rx = [
            self.csi_plot.plot(pen=pg.mkPen(_RX_COLORS[i], width=2)) for i in range(4)
        ]
        self._csi_curves_tones = [
            self.csi_plot.plot(
                pen=pg.mkPen(pg.intColor(i, hues=len(_SAMPLE_TONES)), width=1.4)
            )
            for i in range(len(_SAMPLE_TONES))
        ]
        self._on_csi_mode_changed()

        if splitter is not None:
            insert_at = (
                splitter.indexOf(self._heatmap_panel)
                if self._heatmap_panel is not None
                else splitter.count()
            )
            splitter.insertWidget(insert_at, self.csi_panel)
            splitter.setSizes([64, 280, 420, 0])

    def _on_csi_mode_changed(self) -> None:
        mode, _ = self.csi_mode_combo.currentData()
        show_all = mode == "all"
        for curve in self._csi_curves_rx:
            curve.setVisible(show_all)
        for curve in self._csi_curves_tones:
            curve.setVisible(not show_all)
        self._csi_legend.clear()
        if show_all:
            for i, curve in enumerate(self._csi_curves_rx):
                self._csi_legend.addItem(curve, f"rx-{i + 1}")
        else:
            for i, tone_idx in enumerate(_SAMPLE_TONES):
                self._csi_legend.addItem(
                    self._csi_curves_tones[i], f"tone {tone_idx - 122:+d}"
                )

    def _refresh_csi_line_plot(self) -> None:
        buf = self.detection._stream_buffer
        image = buf.image()  # [1200, 980], newest at bottom
        if image.size == 0:
            return
        down = image[::2]  # 600 points @ 60 Hz across -10..0 s
        n = down.shape[0]
        x = np.linspace(-buf.rounds / 120.0, 0.0, n, dtype=np.float32)
        mode, rx_idx = self.csi_mode_combo.currentData()

        if mode == "all":
            for rx in range(4):
                slc = down[:, rx * 245 : (rx + 1) * 245][:, _TONE_SLICE]
                finite = np.isfinite(slc)
                counts = finite.sum(axis=1)
                sums = np.where(finite, slc, 0.0).sum(axis=1)
                mean_rx = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
                self._csi_curves_rx[rx].setData(x, mean_rx, connect="finite")
        else:
            rx_block = down[:, rx_idx * 245 : (rx_idx + 1) * 245]
            for i, tone_idx in enumerate(_SAMPLE_TONES):
                self._csi_curves_tones[i].setData(
                    x, rx_block[:, tone_idx], connect="finite"
                )

    def _toggle_dev_heatmaps(self, visible: bool) -> None:
        if self._heatmap_panel is None:
            return
        self._heatmap_panel.setVisible(visible)
        splitter = next(
            iter(self.detection.widget.findChildren(QtWidgets.QSplitter)), None
        )
        if splitter is not None:
            splitter.setSizes([64, 240, 260, 320] if visible else [64, 280, 420, 0])

    def _add_eval_toolbar_button(self) -> None:
        toolbar = next(iter(self.window.findChildren(QtWidgets.QToolBar)), None)
        if toolbar is None:
            return
        toolbar.addSeparator()
        self.toggle_heatmaps_btn = QtWidgets.QPushButton("Dev Heatmaps")
        self.toggle_heatmaps_btn.setCheckable(True)
        self.toggle_heatmaps_btn.setChecked(False)
        self.toggle_heatmaps_btn.setToolTip(
            "Show/hide the 3 raw CSI & normalized model-input heatmaps"
        )
        self.toggle_heatmaps_btn.toggled.connect(self._toggle_dev_heatmaps)
        toolbar.addWidget(self.toggle_heatmaps_btn)

        self.toggle_dock_btn = QtWidgets.QPushButton("Eval Dock")
        self.toggle_dock_btn.setCheckable(True)
        self.toggle_dock_btn.setChecked(True)
        self.toggle_dock_btn.setToolTip(
            "Show or collapse the Trial Queue, Free-Roam, and Camera panel"
        )
        self.toggle_dock_btn.toggled.connect(self.eval_dock.setVisible)
        toolbar.addWidget(self.toggle_dock_btn)

    def _build_eval_dock(self, *, start_freeroam: bool) -> None:
        self.eval_dock = QtWidgets.QDockWidget("Live Evaluation & Camera", self.window)
        self.eval_dock.setAllowedAreas(
            QtCore.Qt.DockWidgetArea.RightDockWidgetArea
            | QtCore.Qt.DockWidgetArea.LeftDockWidgetArea
        )
        self.eval_dock.setFeatures(
            QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetClosable
        )

        container = QtWidgets.QWidget()
        container.setMinimumWidth(430)
        root_layout = QtWidgets.QVBoxLayout(container)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.setSpacing(8)

        # Subject identity row
        subj_row = QtWidgets.QHBoxLayout()
        subj_row.addWidget(QtWidgets.QLabel("Subject:"))
        self.subject_edit = QtWidgets.QLineEdit(self.evaluator.subject)
        self.subject_edit.setPlaceholderText("e.g. subject_c, budi (saved to subject.json)")
        self.subject_edit.textChanged.connect(self._on_subject_changed)
        self.subject_group_combo = QtWidgets.QComboBox()
        self.subject_group_combo.addItems(("unseen", "returning", "unknown"))
        idx_grp = self.subject_group_combo.findText(self.evaluator.subject_group)
        if idx_grp >= 0:
            self.subject_group_combo.setCurrentIndex(idx_grp)
        self.subject_group_combo.currentTextChanged.connect(self._on_subject_changed)
        subj_row.addWidget(self.subject_edit, 1)
        subj_row.addWidget(self.subject_group_combo)
        root_layout.addLayout(subj_row)

        # Camera preview box (only if --camera configured)
        self.camera_group = QtWidgets.QGroupBox("Phone Camera Preview")
        cam_layout = QtWidgets.QVBoxLayout(self.camera_group)
        self.cam_status_label = QtWidgets.QLabel("Camera disabled")
        self.cam_image_label = QtWidgets.QLabel("Waiting for camera frames…")
        self.cam_image_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.cam_image_label.setMinimumHeight(180)
        self.cam_image_label.setStyleSheet(
            "background: #0f172a; color: #94a3b8; border-radius: 4px;"
        )
        cam_layout.addWidget(self.cam_status_label)
        cam_layout.addWidget(self.cam_image_label)
        root_layout.addWidget(self.camera_group)
        if self.camera is None:
            self.camera_group.hide()

        # Calibration status reminder
        self.cal_chip = QtWidgets.QLabel(
            "Uncalibrated (threshold 0.500) — complete 10 calibration moves above first"
        )
        self.cal_chip.setWordWrap(True)
        self.cal_chip.setStyleSheet(_CAL_WARN_STYLE)
        root_layout.addWidget(self.cal_chip)

        # Mode tabs: Queue Mode vs Free-Roam Mode
        self.eval_tabs = QtWidgets.QTabWidget()
        self.queue_tab_index = self.eval_tabs.addTab(
            self._build_queue_tab(), f"Trial Queue ({len(self.items)})"
        )
        self.eval_tabs.addTab(self._build_freeroam_tab(), "Free-Roam Mode")
        self.eval_tabs.setCurrentIndex(1 if start_freeroam else 0)
        root_layout.addWidget(self.eval_tabs, 1)

        self.eval_dock.setWidget(container)
        self.window.addDockWidget(
            QtCore.Qt.DockWidgetArea.RightDockWidgetArea, self.eval_dock
        )
        self.eval_dock.visibilityChanged.connect(
            lambda vis: (
                hasattr(self, "toggle_dock_btn")
                and self.toggle_dock_btn.setChecked(vis)
            )
        )

    def _build_queue_tab(self) -> QtWidgets.QWidget:
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setSpacing(6)

        card = QtWidgets.QGroupBox("Current Trial")
        card_layout = QtWidgets.QVBoxLayout(card)
        top_row = QtWidgets.QHBoxLayout()
        self.item_title_label = QtWidgets.QLabel("—")
        self.item_title_label.setStyleSheet("font-weight: 700; font-size: 14px;")
        self.item_badge_label = QtWidgets.QLabel("NON-FALL")
        self.item_badge_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.item_badge_label.setFixedWidth(92)
        top_row.addWidget(self.item_title_label, 1)
        top_row.addWidget(self.item_badge_label)
        card_layout.addLayout(top_row)

        self.item_equip_label = QtWidgets.QLabel("Equipment: —")
        self.item_instr_label = QtWidgets.QLabel("—")
        self.item_instr_label.setWordWrap(True)
        self.trial_state_label = QtWidgets.QLabel("State: Waiting for detector")
        self.trial_state_label.setWordWrap(True)
        self.trial_state_label.setStyleSheet("font-weight: 600;")
        card_layout.addWidget(self.item_equip_label)
        card_layout.addWidget(self.item_instr_label)
        card_layout.addWidget(self.trial_state_label)

        btn_row = QtWidgets.QHBoxLayout()
        self.trial_action_btn = QtWidgets.QPushButton("Start Trial")
        self.trial_action_btn.setMinimumHeight(34)
        self.trial_action_btn.clicked.connect(self._on_trial_action)
        self.trial_skip_btn = QtWidgets.QPushButton("Skip")
        self.trial_skip_btn.clicked.connect(self._on_trial_skip)
        btn_row.addWidget(self.trial_action_btn, 2)
        btn_row.addWidget(self.trial_skip_btn, 1)
        card_layout.addLayout(btn_row)

        opt_row = QtWidgets.QHBoxLayout()
        stop_label = (
            f"Auto-stop ({self.evaluator.action_seconds:g}s)"
            if self.evaluator.action_seconds > 0
            else "Auto-stop"
        )
        self.auto_stop_chk = QtWidgets.QCheckBox(stop_label)
        self.auto_stop_chk.setChecked(self.evaluator.auto_stop_action)
        self.auto_stop_chk.setEnabled(self.evaluator.action_seconds > 0)
        self.auto_stop_chk.setToolTip(
            "Automatically end the Action phase and enter Recovery after the timer"
        )
        self.auto_stop_chk.toggled.connect(
            lambda checked: setattr(self.evaluator, "auto_stop_action", bool(checked))
        )
        self.auto_advance_chk = QtWidgets.QCheckBox("Auto-advance")
        self.auto_advance_chk.setChecked(True)
        opt_row.addWidget(self.auto_stop_chk)
        opt_row.addWidget(self.auto_advance_chk)
        opt_row.addStretch(1)
        card_layout.addLayout(opt_row)
        layout.addWidget(card)

        self.queue_summary_label = QtWidgets.QLabel(f"Done 0/{len(self.items)}")
        self.queue_summary_label.setWordWrap(True)
        self.queue_summary_label.setStyleSheet("font-weight: 600;")
        layout.addWidget(self.queue_summary_label)

        edit_row = QtWidgets.QHBoxLayout()
        edit_row.setSpacing(4)
        self.q_add_btn = QtWidgets.QPushButton("+ Add")
        self.q_edit_btn = QtWidgets.QPushButton("Edit")
        self.q_del_btn = QtWidgets.QPushButton("Del")
        self.q_up_btn = QtWidgets.QPushButton("↑")
        self.q_down_btn = QtWidgets.QPushButton("↓")
        self.q_save_btn = QtWidgets.QPushButton("Save")
        self.q_load_btn = QtWidgets.QPushButton("Load")
        for b in (self.q_up_btn, self.q_down_btn):
            b.setMaximumWidth(28)
        self.q_add_btn.clicked.connect(self._on_queue_add)
        self.q_edit_btn.clicked.connect(self._on_queue_edit)
        self.q_del_btn.clicked.connect(self._on_queue_delete)
        self.q_up_btn.clicked.connect(
            lambda: self.move_queue_item(self.selected_idx, -1)
        )
        self.q_down_btn.clicked.connect(
            lambda: self.move_queue_item(self.selected_idx, 1)
        )
        self.q_save_btn.clicked.connect(self._on_queue_save)
        self.q_load_btn.clicked.connect(self._on_queue_load)
        for btn in (
            self.q_add_btn,
            self.q_edit_btn,
            self.q_del_btn,
            self.q_up_btn,
            self.q_down_btn,
            self.q_save_btn,
            self.q_load_btn,
        ):
            edit_row.addWidget(btn)
        layout.addLayout(edit_row)

        cols = ("#", "Item", "True", "k=1", "k=4", "Peak", "Outcome (k4)")
        self.queue_table = QtWidgets.QTableWidget(0, len(cols))
        self.queue_table.setHorizontalHeaderLabels(cols)
        self.queue_table.verticalHeader().setVisible(False)
        self.queue_table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.queue_table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.queue_table.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.SingleSelection
        )
        hdr = self.queue_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.Stretch)
        for c in range(2, len(cols)):
            hdr.setSectionResizeMode(
                c, QtWidgets.QHeaderView.ResizeMode.ResizeToContents
            )

        self.queue_table.itemSelectionChanged.connect(self._on_queue_selection_changed)
        self.queue_table.cellDoubleClicked.connect(lambda _r, _c: self._on_queue_edit())
        self._rebuild_queue_table()
        layout.addWidget(self.queue_table, 1)
        return tab

    def _build_freeroam_tab(self) -> QtWidgets.QWidget:
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setSpacing(8)

        info = QtWidgets.QLabel(
            "Continuous free-roam mode (Phase 2 & 3). Detector runs blindly on the "
            "live stream. Pressing Start Free-Roam opens the camera recording gate "
            "and counts alarm episodes (4 s merge gap)."
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        self.freeroam_toggle_btn = QtWidgets.QPushButton("Start Free-Roam Session")
        self.freeroam_toggle_btn.setMinimumHeight(36)
        self.freeroam_toggle_btn.clicked.connect(self._on_freeroam_toggle)
        layout.addWidget(self.freeroam_toggle_btn)

        self.freeroam_timer_label = QtWidgets.QLabel("00:00.0  ·  IDLE")
        self.freeroam_timer_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.freeroam_timer_label.setStyleSheet(
            "font-size: 18px; font-weight: 800; padding: 8px; "
            "background: #1e293b; color: #cbd5e1; border: 1px solid #475569; "
            "border-radius: 6px;"
        )
        layout.addWidget(self.freeroam_timer_label)

        markers = QtWidgets.QGroupBox("Timestamped Event Markers (Optional)")
        m_layout = QtWidgets.QVBoxLayout(markers)
        m_btn_row = QtWidgets.QHBoxLayout()
        self.mark_quiet_btn = QtWidgets.QPushButton("Start Quiet/Empty")
        self.mark_fall_btn = QtWidgets.QPushButton("Mark Spontaneous Fall")
        self.mark_quiet_btn.clicked.connect(self._on_freeroam_quiet_toggle)
        self.mark_fall_btn.clicked.connect(self._on_freeroam_mark_fall)
        m_btn_row.addWidget(self.mark_quiet_btn)
        m_btn_row.addWidget(self.mark_fall_btn)
        m_layout.addLayout(m_btn_row)

        note_row = QtWidgets.QHBoxLayout()
        self.freeroam_note_input = QtWidgets.QLineEdit()
        self.freeroam_note_input.setPlaceholderText("Custom event note...")
        self.mark_note_btn = QtWidgets.QPushButton("Log Note")
        self.mark_note_btn.clicked.connect(self._on_freeroam_note)
        note_row.addWidget(self.freeroam_note_input, 1)
        note_row.addWidget(self.mark_note_btn)
        m_layout.addLayout(note_row)
        layout.addWidget(markers)

        self.freeroam_stats_label = QtWidgets.QLabel("Idle")
        self.freeroam_stats_label.setWordWrap(True)
        self.freeroam_stats_label.setStyleSheet(
            "font-size: 13px; font-weight: 600; padding: 6px; "
            "background: #0f172a; color: #e2e8f0; border-radius: 6px;"
        )
        layout.addWidget(self.freeroam_stats_label)

        timeline_lbl = QtWidgets.QLabel(
            "Event Timeline (your markers + live k=4 fall alarms):"
        )
        timeline_lbl.setStyleSheet("font-weight: 600;")
        layout.addWidget(timeline_lbl)

        self._freeroam_log_rendered = 0
        self.freeroam_table = QtWidgets.QTableWidget(0, 3)
        self.freeroam_table.setHorizontalHeaderLabels(("Time", "Event", "Details"))
        self.freeroam_table.verticalHeader().setVisible(False)
        self.freeroam_table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.freeroam_table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.freeroam_table.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.SingleSelection
        )
        fr_hdr = self.freeroam_table.horizontalHeader()
        fr_hdr.setSectionResizeMode(
            0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        fr_hdr.setSectionResizeMode(
            1, QtWidgets.QHeaderView.ResizeMode.ResizeToContents
        )
        fr_hdr.setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.freeroam_table, 1)
        return tab

    # -- engine lifecycle hooks ----------------------------------------

    def _on_subject_changed(self, _value: str = "") -> None:
        self.evaluator.set_subject(
            self.subject_edit.text().strip(),
            self.subject_group_combo.currentText(),
        )
        self._update_window_title()

    def _start_detection(self, models: tuple[str, ...]) -> None:
        self._cal_countdown_end_ns = None
        self._cal_action_start_ns = None
        self._rx_rate_history.clear()
        self._rx_prev_counts = None
        self._rx_last_seen = [0.0, 0.0, 0.0, 0.0]
        self._started_monotonic = time.monotonic()
        self.freeroam.timeline.clear()
        self._freeroam_log_rendered = 0
        self.freeroam_table.setRowCount(0)

        super()._start_detection(models)
        # DetectionView.start() clears self.plot, so re-attach the dashed threshold line.
        init_thresh = (
            self.detection.calibrator.threshold(models[0])[0]
            if models
            else float(self.args.threshold)
        )
        self._install_threshold_line(init_thresh)

        output_str = self._last_backend_config.get("output_dir")
        if output_str:
            out_dir = Path(output_str)
            self.pred_log = PredictionLog(out_dir / "predictions.jsonl")
            self.evaluator.start_run(out_dir, models, self.detection.maximum_age_ns)
            self.evaluator.set_subject(
                self.subject_edit.text().strip(),
                self.subject_group_combo.currentText(),
            )
            self.freeroam.start_run(out_dir, models[0])
            if self.camera is not None:
                self.camera.set_output_dir(out_dir)

    def _stop_engine(self) -> None:
        self._cal_countdown_end_ns = None
        self._cal_action_start_ns = None
        if self.camera is not None:
            self.camera.set_gate(False)
            self.camera.set_output_dir(None)
        if self.freeroam.active:
            self.freeroam.stop_session(time.monotonic_ns())
        super()._stop_engine()

    def shutdown(self) -> None:
        if self.camera is not None:
            self.camera.stop()
        super().shutdown()

    # -- UI actions ----------------------------------------------------

    def _current_clock_and_gen(self) -> tuple[int, int]:
        backend = self.detection.backend
        if backend is None:
            return time.monotonic_ns(), 0
        health = json.loads(backend.health())
        clock_ns = int(health.get("clock_ns") or time.monotonic_ns())
        generation = int(health.get("generation") or 0)
        return clock_ns, generation

    def _on_queue_selection_changed(self) -> None:
        if self.evaluator.state != "idle":
            return
        selected = self.queue_table.selectionModel().selectedRows()
        if selected:
            self.selected_idx = selected[0].row()
            clock_ns, gen = self._current_clock_and_gen()
            self._refresh_queue_ui(clock_ns=clock_ns, generation=gen)

    def _is_calibrator_idle(self) -> bool:
        if self._cal_countdown_end_ns is not None:
            return False
        recorder = getattr(self.detection.calibrator, "recorder", None)
        return recorder is None or recorder.state == "idle"

    def _on_calibration_mark_clicked(self) -> None:
        if self.evaluator.state != "idle":
            QtWidgets.QMessageBox.warning(
                self.window,
                "Trial active",
                "Finish or cancel the active Queue trial before calibrating.",
            )
            return
        if self.detection.backend is None:
            return
        health = json.loads(self.detection.backend.health())
        clock_ns = int(health.get("clock_ns") or time.monotonic_ns())
        generation = int(health.get("generation") or 0)
        recorder = getattr(self.detection.calibrator, "recorder", None)

        if self._cal_countdown_end_ns is not None:
            self._cal_countdown_end_ns = None
            self.detection.mark_button.setText("Start movement")
            self.detection.calibration_status.setText(
                self.detection.calibrator.status(clock_ns)
            )
            self._refresh_phase_bar(clock_ns)
            self._refresh_queue_ui(clock_ns=clock_ns, generation=generation)
            return

        if recorder is not None and recorder.state == "recording":
            self._cal_action_start_ns = None
            self.detection._mark_movement()
            self._refresh_phase_bar(clock_ns)
            self._refresh_queue_ui(clock_ns=clock_ns, generation=generation)
            return

        if (
            recorder is not None
            and recorder.state == "idle"
            and self.detection.calibrator.can_mark(health)
        ):
            if self._cal_countdown_seconds > 0:
                self._cal_countdown_total_ns = int(self._cal_countdown_seconds * 1e9)
                self._cal_countdown_end_ns = clock_ns + self._cal_countdown_total_ns
                self._cal_countdown_gen = generation
                self.detection.mark_button.setText("Cancel countdown")
                self.detection.discard_button.setEnabled(True)
                self.detection.calibration_status.setText(
                    f'GET READY ({self._cal_countdown_seconds:.1f} s) — "{recorder.prompt}"'
                )
            else:
                self.detection._mark_movement()
                self._cal_action_start_ns = clock_ns
            self._refresh_phase_bar(clock_ns)
            self._refresh_queue_ui(clock_ns=clock_ns, generation=generation)

    def _on_calibration_discard_clicked(self) -> None:
        if self._cal_countdown_end_ns is not None:
            self._cal_countdown_end_ns = None
            clock_ns, gen = self._current_clock_and_gen()
            self.detection.mark_button.setText("Start movement")
            self.detection.calibration_status.setText("Calibration countdown cancelled")
            self._refresh_phase_bar(clock_ns)
            self._refresh_queue_ui(clock_ns=clock_ns, generation=gen)
            return
        self._cal_action_start_ns = None
        self.detection._discard_movement()

    def _tick_calibration_phases(
        self, health: dict[str, Any], clock_ns: int, generation: int
    ) -> None:
        recorder = getattr(self.detection.calibrator, "recorder", None)
        if recorder is None:
            return
        if self._cal_countdown_end_ns is not None:
            if (
                generation != self._cal_countdown_gen
                or health.get("error")
                or not health.get("ready")
            ):
                self._cal_countdown_end_ns = None
                self.detection.calibration_status.setText(
                    "Calibration countdown cancelled (acquisition restarted)"
                )
            elif clock_ns >= self._cal_countdown_end_ns:
                self._cal_countdown_end_ns = None
                self.detection.calibrator.mark(health)
                if recorder.state == "recording":
                    self._cal_action_start_ns = clock_ns
                    self.detection.mark_button.setText("Stop movement")
                    self.detection.mark_button.setEnabled(
                        self.detection.calibrator.can_mark(health)
                    )
                self.detection.discard_button.setEnabled(
                    recorder.state != "idle" or bool(recorder.movements)
                )
                self.detection.calibration_status.setText(
                    self.detection.calibrator.status(clock_ns)
                )
            else:
                rem = max(0.0, (self._cal_countdown_end_ns - clock_ns) / 1e9)
                self.detection.mark_button.setText("Cancel countdown")
                self.detection.mark_button.setEnabled(True)
                self.detection.discard_button.setEnabled(True)
                self.detection.calibration_status.setText(
                    f'GET READY ({rem:.1f} s) — "{recorder.prompt}"'
                )
        elif recorder.state == "recording":
            if self._cal_action_start_ns is None:
                self._cal_action_start_ns = (
                    getattr(recorder, "_begin_ns", 0) or clock_ns
                )
            if (
                self.cal_auto_stop_chk.isChecked()
                and self._cal_action_seconds > 0
                and (clock_ns - self._cal_action_start_ns)
                >= int(self._cal_action_seconds * 1e9)
            ):
                self._cal_action_start_ns = None
                self.detection.calibrator.mark(health)
                self.detection.mark_button.setText("Start movement")
                self.detection.mark_button.setEnabled(
                    self.detection.calibrator.can_mark(health)
                )
                self.detection.discard_button.setEnabled(
                    recorder.state != "idle" or bool(recorder.movements)
                )
                self.detection.calibration_status.setText(
                    self.detection.calibrator.status(clock_ns)
                )
        else:
            self._cal_action_start_ns = None

    def _on_trial_action(self) -> None:
        clock_ns, gen = self._current_clock_and_gen()
        if self.evaluator.state == "idle":
            if not self._is_calibrator_idle():
                QtWidgets.QMessageBox.warning(
                    self.window,
                    "Calibration active",
                    "Finish or discard the active calibration movement before starting a test trial.",
                )
                return
            if self.freeroam.active:
                self.freeroam.stop_session(clock_ns)
            item = self.items[self.selected_idx]
            self.evaluator.begin_trial(item, clock_ns, gen)
        elif self.evaluator.state in ("countdown", "recording"):
            self.evaluator.stop_trial(clock_ns)
        self._sync_camera_gate()
        self._refresh_phase_bar(clock_ns)
        self._refresh_queue_ui(clock_ns=clock_ns, generation=gen)

    def _on_trial_skip(self) -> None:
        if self.evaluator.state != "idle":
            return
        item = self.items[self.selected_idx]
        res = self.evaluator.skip_item(item)
        self._update_table_row(res)
        self._advance_to_next_pending()
        clock_ns, gen = self._current_clock_and_gen()
        self._refresh_queue_ui(clock_ns=clock_ns, generation=gen)

    def _on_freeroam_toggle(self) -> None:
        clock_ns, _ = self._current_clock_and_gen()
        if self.freeroam.active:
            self.freeroam.stop_session(clock_ns)
        else:
            if self.evaluator.state != "idle":
                return
            self.freeroam.start_session(clock_ns)
        self._sync_camera_gate()
        self._refresh_phase_bar(clock_ns)
        self._refresh_freeroam_ui()

    def _on_freeroam_quiet_toggle(self) -> None:
        if not self.freeroam.active:
            return
        clock_ns, _ = self._current_clock_and_gen()
        self.freeroam.toggle_quiet(clock_ns)
        self._refresh_phase_bar(clock_ns)
        self._refresh_freeroam_ui()

    def _on_freeroam_mark_fall(self) -> None:
        if not self.freeroam.active:
            return
        clock_ns, _ = self._current_clock_and_gen()
        self.freeroam.mark_fall(clock_ns)
        self._refresh_freeroam_ui()

    def _add_freeroam_marker(self, kind: str, note: str) -> None:
        if not self.freeroam.active:
            return
        clock_ns, _ = self._current_clock_and_gen()
        self.freeroam.add_marker(kind, clock_ns, note)
        self._refresh_freeroam_ui()

    def _on_freeroam_note(self) -> None:
        text = self.freeroam_note_input.text().strip()
        if not text:
            return
        self.freeroam_note_input.clear()
        self._add_freeroam_marker("note", text)

    def _sync_camera_gate(self) -> None:
        if self.camera is None:
            return
        if self.evaluator.state in ("recording", "settling"):
            item = self.items[self.selected_idx]
            self.camera.set_gate(True, f"trial_{item.id:02d}_{item.activity_label}")
        elif self.freeroam.active:
            self.camera.set_gate(True, "freeroam")
        else:
            self.camera.set_gate(False)

    # -- display tick --------------------------------------------------

    def tick(self) -> None:
        super().tick()
        self._refresh_camera_preview()
        if not self.running or self.detection.backend is None:
            self.alert_banner.setText("Live view / detector stopped")
            self.alert_banner.setStyleSheet(_ALERT_WAIT_STYLE)
            self._set_rx_standby()
            self._set_phase_bar("idle", 0.0, "Idle — detector stopped")
            return

        self._refresh_csi_line_plot()
        new_rows = self.pred_log.read() if self.pred_log is not None else []
        health = json.loads(self.detection.backend.health())
        clock_ns = int(health.get("clock_ns") or time.monotonic_ns())
        generation = int(health.get("generation") or 0)

        self._tick_calibration_phases(health, clock_ns, generation)
        finished_trial = self.evaluator.update(
            new_rows, clock_ns, generation, self.detection.calibrator.threshold
        )
        self.freeroam.update(new_rows, clock_ns, self.detection.calibrator.threshold)

        if finished_trial is not None:
            self._update_table_row(finished_trial)
            if (
                finished_trial.status in ("completed", "unknown")
                and self.auto_advance_chk.isChecked()
            ):
                self._advance_to_next_pending()

        self._sync_camera_gate()
        self._refresh_rx_status(health, clock_ns)
        self._refresh_phase_bar(clock_ns)
        self._refresh_alert_and_calibration_chips(health, clock_ns, generation)
        self._refresh_queue_ui(clock_ns=clock_ns, generation=generation)
        self._refresh_freeroam_ui()

    def _set_phase_bar(self, phase: str, progress: float, text: str) -> None:
        val = max(0, min(1000, round(1000.0 * progress)))
        self.phase_bar.setValue(val)
        self.phase_bar.setFormat(text)
        if self._last_phase_style != phase:
            chunk_col, text_col, border_col = _PHASE_COLORS.get(
                phase, _PHASE_COLORS["idle"]
            )
            self.phase_bar.setStyleSheet(
                "QProgressBar { background: #0f172a; color: "
                f"{text_col}; border: 1px solid {border_col}; border-radius: 6px; "
                "font-weight: 700; font-size: 13px; text-align: center; } "
                f"QProgressBar::chunk {{ background: {chunk_col}; border-radius: 5px; }}"
            )
            self._last_phase_style = phase

    def _refresh_phase_bar(self, clock_ns: int) -> None:
        st = self.evaluator.state
        active = self.evaluator.active_item
        if st == "countdown" and active is not None:
            total = max(0.1, self.evaluator.countdown_seconds)
            rem = self.evaluator.countdown_remaining_s(clock_ns)
            self._set_phase_bar(
                "countdown",
                1.0 - rem / total,
                f"COUNTDOWN (GET READY): {rem:.1f} s left — #{active.id} {active.name}",
            )
            return
        if st == "recording" and active is not None:
            elapsed = self.evaluator.action_elapsed_s(clock_ns)
            rem = self.evaluator.action_remaining_s(clock_ns)
            if rem is not None and self.evaluator.action_seconds > 0:
                total = self.evaluator.action_seconds
                self._set_phase_bar(
                    "action",
                    elapsed / total,
                    f"ACTION (PERFORM NOW): {rem:.1f} s left ({elapsed:.1f}/{total:.0f} s) — #{active.id} {active.name}",
                )
            else:
                self._set_phase_bar(
                    "action",
                    1.0,
                    f"ACTION (PERFORM NOW): {elapsed:.1f} s — #{active.id} {active.name} (press Stop Trial when done)",
                )
            return
        if st == "settling" and active is not None:
            total = max(0.1, self.evaluator.settle_total_s())
            rem = self.evaluator.settle_remaining_s(clock_ns)
            self._set_phase_bar(
                "recovery",
                1.0 - rem / total,
                f"RECOVERY (STAY STILL): {rem:.1f} s left — #{active.id} {active.name}",
            )
            return

        recorder = getattr(self.detection.calibrator, "recorder", None)
        if recorder is not None:
            if (
                self._cal_countdown_end_ns is not None
                and self._cal_countdown_total_ns > 0
            ):
                total = max(0.1, self._cal_countdown_total_ns / 1e9)
                rem = max(0.0, (self._cal_countdown_end_ns - clock_ns) / 1e9)
                self._set_phase_bar(
                    "countdown",
                    1.0 - rem / total,
                    f'CALIBRATION COUNTDOWN (GET READY): {rem:.1f} s left — "{recorder.prompt}"',
                )
                return
            if recorder.state == "recording":
                start_ns = (
                    self._cal_action_start_ns
                    or getattr(recorder, "_begin_ns", 0)
                    or clock_ns
                )
                elapsed = max(0.0, (clock_ns - start_ns) / 1e9)
                if self.cal_auto_stop_chk.isChecked() and self._cal_action_seconds > 0:
                    total = self._cal_action_seconds
                    rem = max(0.0, total - elapsed)
                    self._set_phase_bar(
                        "action",
                        elapsed / total,
                        f'CALIBRATION ACTION (PERFORM NOW): {rem:.1f} s left ({elapsed:.1f}/{total:.0f} s) — "{recorder.prompt}"',
                    )
                else:
                    self._set_phase_bar(
                        "action",
                        1.0,
                        f'CALIBRATION ACTION (PERFORM NOW): {elapsed:.1f} s — "{recorder.prompt}"',
                    )
                return
            if recorder.state == "settling":
                total = max(0.1, recorder.settle_ns / 1e9)
                rem = recorder.settle_remaining_ns(clock_ns) / 1e9
                self._set_phase_bar(
                    "recovery",
                    1.0 - rem / total,
                    f"CALIBRATION RECOVERY (STAY STILL): {rem:.1f} s left",
                )
                return

        if self.freeroam.active:
            t_str = _format_mmss(self.freeroam.elapsed_ns / 1e9)
            k4_cnt = self.freeroam.stats()["episodes_k4"]
            if self.freeroam.quiet_active:
                self._set_phase_bar(
                    "recovery",
                    1.0,
                    f"FREE-ROAM · QUIET/EMPTY · {t_str} · k4 alarms: {k4_cnt}",
                )
            else:
                self._set_phase_bar(
                    "action",
                    1.0,
                    f"FREE-ROAM · ROAMING · {t_str} · k4 alarms: {k4_cnt}",
                )
            return

        self._set_phase_bar("idle", 0.0, "Idle — ready for Calibration or Trial Queue")

    def _set_rx_standby(self) -> None:
        self.gw_pill.setText("GW: standby")
        self.gw_pill.setStyleSheet(_RX_PILL_STYLES["WAIT"])
        for i, pill in enumerate(self.rx_pills):
            pill.setText(f"● rx-{i + 1}: WAIT")
            pill.setStyleSheet(_RX_PILL_STYLES["WAIT"])
        self.rx_online_summary.setText("RX: 0/4 online")

    def _refresh_rx_status(self, health: dict[str, Any], clock_ns: int) -> None:
        gw_state = str(health.get("state") or "unknown")
        generation = int(health.get("generation") or 0)
        if health.get("error") or gw_state in ("stopped", "error"):
            gw_style = _RX_PILL_STYLES["OFFLINE"]
        elif gw_state == "running":
            gw_style = _RX_PILL_STYLES["ONLINE"]
        elif gw_state in ("restarting_radio", "starting_radio"):
            gw_style = _RX_PILL_STYLES["LOW"]
        else:
            gw_style = _RX_PILL_STYLES["WAIT"]
        self.gw_pill.setText(f"GW: {gw_state} (seg {generation})")
        self.gw_pill.setStyleSheet(gw_style)

        now_m = time.monotonic()
        records = health.get("records")
        counts: list[int] | None = None
        if isinstance(records, (list, tuple)) and len(records) >= 4:
            counts = [int(records[i]) for i in range(4)]
            if self._rx_prev_counts is not None and any(
                counts[i] < self._rx_prev_counts[i] for i in range(4)
            ):
                self._rx_rate_history.clear()
                self._rx_last_seen = [0.0, 0.0, 0.0, 0.0]
                self._rx_prev_counts = None
            for i in range(4):
                if (self._rx_prev_counts is None and counts[i] > 0) or (
                    self._rx_prev_counts is not None
                    and counts[i] > self._rx_prev_counts[i]
                ):
                    self._rx_last_seen[i] = now_m
            self._rx_prev_counts = counts
            self._rx_rate_history.append((now_m, tuple(counts)))
            while (
                len(self._rx_rate_history) > 1
                and now_m - self._rx_rate_history[1][0] > 1.5
            ):
                self._rx_rate_history.popleft()

        rates = [0.0, 0.0, 0.0, 0.0]
        if len(self._rx_rate_history) >= 2:
            dt = self._rx_rate_history[-1][0] - self._rx_rate_history[0][0]
            if dt > 0.05:
                for i in range(4):
                    rates[i] = max(
                        0.0,
                        (
                            self._rx_rate_history[-1][1][i]
                            - self._rx_rate_history[0][1][i]
                        )
                        / dt,
                    )

        cov_list: list[float] | None = None
        if self.detection.models:
            latest = self.detection._latest.get(self.detection.models[0], {})
            end_ns = latest.get("end_ns")
            fresh = (
                end_ns is not None
                and (clock_ns - int(end_ns)) <= self.detection.maximum_age_ns
            )
            raw_cov = latest.get("coverage")
            if fresh and isinstance(raw_cov, (list, tuple)) and len(raw_cov) >= 4:
                cov_list = [float(raw_cov[i]) for i in range(4)]

        min_cov = float(getattr(self.args, "minimum_coverage", 0.7))
        online_count = 0
        low_count = 0
        for i in range(4):
            seen_at = self._rx_last_seen[i]
            recent = seen_at > 0 and (now_m - seen_at) <= 2.5
            cov_val = cov_list[i] if cov_list is not None else None
            if gw_state == "waiting_for_gateway" and not recent:
                state_key = "WAIT"
                label = f"● rx-{i + 1}: WAIT"
            elif recent:
                if cov_val is not None and cov_val < min_cov:
                    state_key = "LOW"
                    low_count += 1
                else:
                    state_key = "ONLINE"
                online_count += 1
                rate_part = (
                    f" {rates[i]:.0f}/s" if len(self._rx_rate_history) >= 2 else ""
                )
                cov_part = f" · {100 * cov_val:.0f}%" if cov_val is not None else ""
                label = f"● rx-{i + 1}: {state_key}{rate_part}{cov_part}"
            elif now_m - self._started_monotonic > 2.5:
                state_key = "OFFLINE"
                label = f"● rx-{i + 1}: OFFLINE"
            else:
                state_key = "WAIT"
                label = f"● rx-{i + 1}: WAIT"
            self.rx_pills[i].setText(label)
            self.rx_pills[i].setStyleSheet(_RX_PILL_STYLES[state_key])

        if low_count > 0:
            self.rx_online_summary.setText(
                f"RX: {online_count}/4 online ({low_count} low cov)"
            )
        else:
            self.rx_online_summary.setText(f"RX: {online_count}/4 online")

    def _refresh_alert_and_calibration_chips(
        self, health: dict[str, Any], clock_ns: int, generation: int
    ) -> None:
        models = self.detection.models
        if not models:
            return
        primary = models[0]
        threshold, calibrated = self.detection.calibrator.threshold(primary)
        self.threshold_line.setPos(threshold)
        if calibrated:
            self.cal_chip.setText(
                f"Calibrated threshold τ = {threshold:.4f} ({primary})"
            )
            self.cal_chip.setStyleSheet(_CAL_OK_STYLE)
        else:
            self.cal_chip.setText(
                f"Uncalibrated (threshold {threshold:.3f}) — perform 10 calibration moves above"
            )
            self.cal_chip.setStyleSheet(_CAL_WARN_STYLE)

        latest = self.detection._latest.get(primary, {})
        end_ns = latest.get("end_ns")
        same_gen = bool(latest) and int(latest.get("generation") or 0) == generation
        stale = (
            same_gen
            and end_ns is not None
            and (clock_ns - int(end_ns)) > self.detection.maximum_age_ns
        )
        score = None if (not same_gen or stale) else latest.get("score")
        gw_state = str(health.get("state") or "")

        if health.get("error"):
            self.alert_banner.setText(f"Backend error: {health['error']}")
            self.alert_banner.setStyleSheet(_ALERT_FALL_STYLE)
        elif gw_state == "waiting_for_gateway":
            self.alert_banner.setText("Waiting for ESP32-C6 USB gateway…")
            self.alert_banner.setStyleSheet(_ALERT_WAIT_STYLE)
        elif gw_state in ("starting_radio", "restarting_radio"):
            self.alert_banner.setText(
                "ESP radio restarting — auto-recovering (buttons locked briefly)…"
            )
            self.alert_banner.setStyleSheet(_ALERT_WAIT_STYLE)
        elif score is None:
            min_cov = float(getattr(self.args, "minimum_coverage", 0.7))
            raw_cov = latest.get("coverage") if (same_gen and not stale) else None
            low_rx = []
            if isinstance(raw_cov, (list, tuple)):
                for i, cov in enumerate(raw_cov[:4]):
                    if float(cov) < min_cov:
                        low_rx.append(f"rx-{i + 1} {100 * float(cov):.0f}%")
            if not same_gen:
                last_reset = str(health.get("last_reset") or "")
                reset_hint = f" · {last_reset}" if last_reset else ""
                reason = (
                    f"Buffering new 6 s window (segment {generation}{reset_hint}) "
                    "— buttons unlock in ~7 s…"
                )
            elif stale:
                reason = "CSI stream stalled — waiting for fresh packets…"
            elif low_rx:
                reason = (
                    f"Low RX coverage ({', '.join(low_rx)} < {100 * min_cov:.0f}%) "
                    "— window unscored"
                )
            else:
                reason = f"Waiting for scored window (segment {generation})…"
            self.alert_banner.setText(reason)
            self.alert_banner.setStyleSheet(_ALERT_WAIT_STYLE)
        elif float(score) >= threshold:
            self.alert_banner.setText(
                f"FALL CANDIDATE DETECTED!   score={float(score):.4f} ≥ τ={threshold:.4f}"
            )
            self.alert_banner.setStyleSheet(_ALERT_FALL_STYLE)
        else:
            self.alert_banner.setText(
                f"NORMAL (non-fall)   score={float(score):.4f} < τ={threshold:.4f}"
            )
            self.alert_banner.setStyleSheet(_ALERT_IDLE_STYLE)

    def _refresh_camera_preview(self) -> None:
        if self.camera is None:
            return
        rgb, st = self.camera.latest_preview()
        rec_txt = f" · REC ({st['frames_written']} frames)" if st["gate_open"] else ""
        err_txt = f" · {st['error']}" if st["error"] else ""
        self.cam_status_label.setText(
            f"{st['state']} · {st['fps']:.1f} fps{rec_txt}{err_txt}"
        )
        if rgb is not None and st["seq"] != self._last_cam_seq:
            self._last_cam_seq = st["seq"]
            h, w, ch = rgb.shape
            qimg = QtGui.QImage(
                rgb.data, w, h, ch * w, QtGui.QImage.Format.Format_RGB888
            )
            pix = QtGui.QPixmap.fromImage(qimg).scaled(
                self.cam_image_label.width(),
                self.cam_image_label.height(),
                QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                QtCore.Qt.TransformationMode.FastTransformation,
            )
            self.cam_image_label.setPixmap(pix)

    def _refresh_queue_ui(self, *, clock_ns: int, generation: int) -> None:
        item = self.items[self.selected_idx]
        self.item_title_label.setText(f"#{item.id}/{len(self.items)} · {item.name}")
        if item.is_fall:
            self.item_badge_label.setText("TRUE: FALL")
            self.item_badge_label.setStyleSheet(
                "background: #dc2626; color: white; border-radius: 4px; "
                "padding: 3px 6px; font-weight: 700;"
            )
        else:
            self.item_badge_label.setText("NON-FALL")
            self.item_badge_label.setStyleSheet(
                "background: #2563eb; color: white; border-radius: 4px; "
                "padding: 3px 6px; font-weight: 700;"
            )
        self.item_equip_label.setText(f"Equipment: {item.equipment}")
        self.item_instr_label.setText(item.instruction)

        st = self.evaluator.state
        cal_idle = self._is_calibrator_idle()
        if st == "countdown":
            rem = self.evaluator.countdown_remaining_s(clock_ns)
            self.trial_state_label.setText(f"GET READY… starting in {rem:.1f} s")
            self.trial_action_btn.setText("Cancel")
            self.trial_action_btn.setEnabled(True)
            self.trial_skip_btn.setEnabled(False)
            self.queue_table.setEnabled(False)
        elif st == "recording":
            rem = self.evaluator.action_remaining_s(clock_ns)
            elapsed = self.evaluator.action_elapsed_s(clock_ns)
            if rem is not None:
                self.trial_state_label.setText(
                    f"ACTION — perform movement ({rem:.1f} s left, or press Stop Trial)"
                )
            else:
                self.trial_state_label.setText(
                    f"RECORDING ({elapsed:.1f} s) — perform movement, then press Stop Trial"
                )
            self.trial_action_btn.setText("Stop Trial")
            self.trial_action_btn.setEnabled(True)
            self.trial_skip_btn.setEnabled(False)
            self.queue_table.setEnabled(False)
        elif st == "settling":
            rem = self.evaluator.settle_remaining_s(clock_ns)
            self.trial_state_label.setText(f"SETTLING — stay still ({rem:.1f} s left)")
            self.trial_action_btn.setText(f"Settling {rem:.1f}s…")
            self.trial_action_btn.setEnabled(False)
            self.trial_skip_btn.setEnabled(False)
            self.queue_table.setEnabled(False)
        else:
            self.trial_state_label.setText(self.evaluator.message)
            can_start = (
                bool(self.running) and cal_idle and self.evaluator.ready(generation)
            )
            already_done = item.id in self.evaluator.results
            self.trial_action_btn.setText(
                "Retry Trial" if already_done else "Start Trial"
            )
            self.trial_action_btn.setEnabled(can_start)
            self.trial_skip_btn.setEnabled(bool(self.running) and cal_idle)
            self.queue_table.setEnabled(True)

        idle = st == "idle"
        self.q_add_btn.setEnabled(idle)
        self.q_edit_btn.setEnabled(idle and bool(self.items))
        self.q_del_btn.setEnabled(idle and len(self.items) > 1)
        self.q_up_btn.setEnabled(idle and self.selected_idx > 0)
        self.q_down_btn.setEnabled(idle and self.selected_idx < len(self.items) - 1)
        self.q_save_btn.setEnabled(idle and bool(self.items))
        self.q_load_btn.setEnabled(idle)

        summary = summarize_results(list(self.evaluator.results.values()))
        k1 = summary["k1"]
        k4 = summary["k4"]
        k1_rec = "—" if k1["recall"] is None else f"{100 * k1['recall']:.0f}%"
        k1_fpr = "—" if k1["fpr"] is None else f"{100 * k1['fpr']:.0f}%"
        k4_rec = "—" if k4["recall"] is None else f"{100 * k4['recall']:.0f}%"
        k4_fpr = "—" if k4["fpr"] is None else f"{100 * k4['fpr']:.0f}%"
        self.queue_summary_label.setText(
            f"Done {summary['total_completed']}/{len(self.items)} | "
            f"k=1 Rec {k1_rec}, FPR {k1_fpr} | "
            f"k={self.evaluator.debounce_hops} Rec {k4_rec}, FPR {k4_fpr}"
        )

    def _refresh_freeroam_ui(self) -> None:
        s = self.freeroam.stats()
        active = bool(s["active"])
        quiet = bool(s["quiet_active"])
        time_str = _format_mmss(s["elapsed_s"], tenths=True)

        if active:
            self.freeroam_toggle_btn.setText("Stop Free-Roam Session")
            self.freeroam_toggle_btn.setStyleSheet(
                "background: #991b1b; color: #ffffff; font-weight: 700; border-radius: 5px;"
            )
        else:
            self.freeroam_toggle_btn.setText("Start Free-Roam Session")
            self.freeroam_toggle_btn.setStyleSheet("")
        self.freeroam_toggle_btn.setEnabled(
            bool(self.running) and self.evaluator.state == "idle"
        )

        self.mark_quiet_btn.setEnabled(active)
        self.mark_fall_btn.setEnabled(active)
        self.mark_note_btn.setEnabled(active)
        self.freeroam_note_input.setEnabled(active)

        if active and quiet:
            self.mark_quiet_btn.setText("End Quiet/Empty")
            self.mark_quiet_btn.setStyleSheet(
                "background: #1d4ed8; color: #ffffff; font-weight: 700; border-radius: 5px; padding: 5px;"
            )
            self.freeroam_timer_label.setText(f"{time_str}  ·  QUIET / EMPTY")
            self.freeroam_timer_label.setStyleSheet(
                "font-size: 18px; font-weight: 800; padding: 8px; "
                "background: #1e3a8a; color: #dbeafe; border: 1px solid #60a5fa; "
                "border-radius: 6px;"
            )
        elif active:
            self.mark_quiet_btn.setText("Start Quiet/Empty")
            self.mark_quiet_btn.setStyleSheet("")
            self.freeroam_timer_label.setText(f"{time_str}  ·  ROAMING (ACTIVE)")
            self.freeroam_timer_label.setStyleSheet(
                "font-size: 18px; font-weight: 800; padding: 8px; "
                "background: #14532d; color: #dcfce7; border: 1px solid #22c55e; "
                "border-radius: 6px;"
            )
        else:
            self.mark_quiet_btn.setText("Start Quiet/Empty")
            self.mark_quiet_btn.setStyleSheet("")
            self.freeroam_timer_label.setText(f"{time_str}  ·  IDLE")
            self.freeroam_timer_label.setStyleSheet(
                "font-size: 18px; font-weight: 800; padding: 8px; "
                "background: #1e293b; color: #cbd5e1; border: 1px solid #475569; "
                "border-radius: 6px;"
            )

        self.freeroam_stats_label.setText(
            f"k=1 alarms: {s['episodes_k1']} ({s['ep_hr_k1']:.1f}/hr)  |  "
            f"k={self.freeroam.debounce_hops} alarms: {s['episodes_k4']} ({s['ep_hr_k4']:.1f}/hr)\n"
            f"Fall marks: {s['fall_marks']}  |  Windows scored: {s['scored_windows']}/{s['published_windows']}"
        )

        total = len(self.freeroam.timeline)
        if total < self._freeroam_log_rendered:
            self.freeroam_table.setRowCount(0)
            self._freeroam_log_rendered = 0
        if total > self._freeroam_log_rendered:
            tag_styles = {
                "freeroam_start": ("START", "#14532d", "#dcfce7"),
                "freeroam_stop": ("STOP", "#334155", "#e2e8f0"),
                "quiet_start": ("QUIET START", "#1e3a8a", "#dbeafe"),
                "quiet_end": ("QUIET END", "#0f766e", "#ccfbf1"),
                "spontaneous_fall": ("FALL MARKED", "#78350f", "#fef3c7"),
                "alarm_k4": ("ALARM (k=4)", "#991b1b", "#fee2e2"),
                "note": ("NOTE", "#1e293b", "#e2e8f0"),
            }
            for entry in self.freeroam.timeline[self._freeroam_log_rendered :]:
                row = self.freeroam_table.rowCount()
                self.freeroam_table.insertRow(row)
                t_cell = QtWidgets.QTableWidgetItem(
                    _format_mmss(entry["elapsed_s"], tenths=True)
                )
                label, bg, fg = tag_styles.get(
                    entry["event_type"],
                    (entry["event_type"], "#1e293b", "#e2e8f0"),
                )
                ev_cell = QtWidgets.QTableWidgetItem(label)
                ev_cell.setBackground(QtGui.QColor(bg))
                ev_cell.setForeground(QtGui.QColor(fg))
                note_cell = QtWidgets.QTableWidgetItem(str(entry["note"]))
                self.freeroam_table.setItem(row, 0, t_cell)
                self.freeroam_table.setItem(row, 1, ev_cell)
                self.freeroam_table.setItem(row, 2, note_cell)
            self._freeroam_log_rendered = total
            self.freeroam_table.scrollToBottom()

    def _update_table_row(self, res: TrialResult) -> None:
        row = self._item_index_by_id.get(res.item_id)
        if row is None:
            return
        det1 = "—" if res.detected_k1 is None else ("YES" if res.detected_k1 else "NO")
        det4 = "—" if res.detected_k4 is None else ("YES" if res.detected_k4 else "NO")
        peak = "—" if res.peak_score is None else f"{res.peak_score:.3f}"
        self.queue_table.item(row, 3).setText(det1)
        self.queue_table.item(row, 4).setText(det4)
        self.queue_table.item(row, 5).setText(peak)
        out_item = self.queue_table.item(row, 6)
        out_item.setText(res.outcome_k4)
        colors = {
            "TP": ("#14532d", "#dcfce7"),
            "TN": ("#1e3a8a", "#dbeafe"),
            "FN": ("#7f1d1d", "#fee2e2"),
            "FP": ("#78350f", "#fef3c7"),
        }
        if res.outcome_k4 in colors:
            bg, fg = colors[res.outcome_k4]
            out_item.setBackground(QtGui.QColor(bg))
            out_item.setForeground(QtGui.QColor(fg))
        else:
            out_item.setBackground(QtGui.QBrush())
            out_item.setForeground(QtGui.QBrush())

    def _advance_to_next_pending(self) -> None:
        total = len(self.items)
        if total == 0:
            return
        for offset in range(1, total + 1):
            idx = (self.selected_idx + offset) % total
            if self.items[idx].id not in self.evaluator.results:
                self.selected_idx = idx
                self.queue_table.selectRow(idx)
                return

    # -- queue editor --------------------------------------------------

    def _rebuild_queue_table(self) -> None:
        self._item_index_by_id = {it.id: i for i, it in enumerate(self.items)}
        blocked = self.queue_table.blockSignals(True)
        try:
            self.queue_table.setRowCount(len(self.items))
            for idx, item in enumerate(self.items):
                self.queue_table.setItem(
                    idx, 0, QtWidgets.QTableWidgetItem(str(item.id))
                )
                self.queue_table.setItem(idx, 1, QtWidgets.QTableWidgetItem(item.name))
                true_txt = "FALL" if item.is_fall else "NON-FALL"
                self.queue_table.setItem(idx, 2, QtWidgets.QTableWidgetItem(true_txt))
                for c in range(3, 7):
                    self.queue_table.setItem(idx, c, QtWidgets.QTableWidgetItem("—"))
                if item.id in self.evaluator.results:
                    self._update_table_row(self.evaluator.results[item.id])
            if self.items:
                self.selected_idx = max(0, min(self.selected_idx, len(self.items) - 1))
                self.queue_table.selectRow(self.selected_idx)
        finally:
            self.queue_table.blockSignals(blocked)
        if hasattr(self, "eval_tabs") and hasattr(self, "queue_tab_index"):
            self.eval_tabs.setTabText(
                self.queue_tab_index, f"Trial Queue ({len(self.items)})"
            )

    def add_queue_item(self, item: QueueItem, *, after_idx: int | None = None) -> int:
        pos = (
            len(self.items)
            if after_idx is None
            else max(0, min(after_idx + 1, len(self.items)))
        )
        self.items.insert(pos, item)
        self.selected_idx = pos
        self._rebuild_queue_table()
        clock_ns, gen = self._current_clock_and_gen()
        self._refresh_queue_ui(clock_ns=clock_ns, generation=gen)
        return pos

    def edit_queue_item(self, idx: int, updated: QueueItem) -> None:
        if not 0 <= idx < len(self.items):
            return
        self.items[idx] = updated
        self.selected_idx = idx
        self._rebuild_queue_table()
        clock_ns, gen = self._current_clock_and_gen()
        self._refresh_queue_ui(clock_ns=clock_ns, generation=gen)

    def delete_queue_item(self, idx: int) -> None:
        if len(self.items) <= 1 or not 0 <= idx < len(self.items):
            return
        removed = self.items.pop(idx)
        self.evaluator.results.pop(removed.id, None)
        self.selected_idx = min(idx, len(self.items) - 1)
        self._rebuild_queue_table()
        clock_ns, gen = self._current_clock_and_gen()
        self._refresh_queue_ui(clock_ns=clock_ns, generation=gen)

    def move_queue_item(self, idx: int, delta: int) -> None:
        if self.evaluator.state != "idle":
            return
        target = idx + delta
        if not (0 <= idx < len(self.items) and 0 <= target < len(self.items)):
            return
        self.items[idx], self.items[target] = self.items[target], self.items[idx]
        self.selected_idx = target
        self._rebuild_queue_table()
        clock_ns, gen = self._current_clock_and_gen()
        self._refresh_queue_ui(clock_ns=clock_ns, generation=gen)

    def _next_item_id(self) -> int:
        return max((it.id for it in self.items), default=0) + 1

    def _on_queue_add(self) -> None:
        if self.evaluator.state != "idle":
            return
        dlg = QueueItemDialog(self.window)
        if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            self.add_queue_item(
                dlg.build_item(self._next_item_id()), after_idx=self.selected_idx
            )

    def _on_queue_edit(self) -> None:
        if self.evaluator.state != "idle" or not self.items:
            return
        current = self.items[self.selected_idx]
        dlg = QueueItemDialog(self.window, item=current)
        if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            self.edit_queue_item(self.selected_idx, dlg.build_item(current.id))

    def _on_queue_delete(self) -> None:
        if self.evaluator.state != "idle":
            return
        self.delete_queue_item(self.selected_idx)

    def _on_queue_save(self) -> None:
        if not self.items:
            return
        start_dir = str(self.queue_path.parent)
        chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
            self.window, "Save Trial Queue", str(self.queue_path), "JSON (*.json)"
        )
        if chosen:
            path = Path(chosen)
            save_queue(path, self.items, meta=self.queue_meta)
            self.queue_path = path
            _ = start_dir

    def _on_queue_load(self) -> None:
        if self.evaluator.state != "idle":
            return
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
            self.window,
            "Load Trial Queue",
            str(self.queue_path.parent),
            "JSON (*.json)",
        )
        if chosen:
            path = Path(chosen)
            meta, items = load_queue(path)
            self.queue_path = path
            self.queue_meta = dict(meta)
            self.queue_title = str(meta.get("title", path.stem))
            self.items = items
            self.selected_idx = 0
            self.evaluator.results.clear()
            self._rebuild_queue_table()
            clock_ns, gen = self._current_clock_and_gen()
            self._refresh_queue_ui(clock_ns=clock_ns, generation=gen)


def _linux_clock_slew_warning() -> str | None:
    """Warn when Linux ``CLOCK_MONOTONIC`` is slewed (``adjtimex tick != 10000``)."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        libc = ctypes.CDLL("libc.so.6")
        buf = (ctypes.c_long * 26)()
        if libc.adjtimex(buf) < 0:
            return None
        tick = int(buf[11])
    except OSError:
        return None
    if tick > 0 and abs(tick - 10000) > 10:
        return (
            f"[live_eval] WARNING: kernel CLOCK_MONOTONIC is slewed (tick={tick} vs "
            "normal 10000 — usually systemd-timesyncd fighting WSL2 Hyper-V time sync). "
            "Fix immediately in WSL2 (no reboot needed):\n"
            "  sudo systemctl disable --now systemd-timesyncd\n"
            '  sudo python3 -c \'import ctypes; libc=ctypes.CDLL("libc.so.6"); '
            "buf=(ctypes.c_long*26)(); buf[0]=0x4002; buf[2]=0; buf[11]=10000; "
            'assert libc.adjtimex(buf) >= 0; print("tick reset to 10000")\''
        )
    return None


def main(argv: list[str] | None = None) -> int:
    """Launch ``live_eval`` GUI (or ``--headless`` mode)."""
    cli = build_eval_parser()
    args = cli.parse_args(argv)
    if args.live_view:
        args.models = []
    if args.subject.strip() and args.output_dir is None:
        args.output_dir = Path("data/experiments/detector") / sanitize_subject(
            args.subject
        )
    if args.output_dir is not None and not args.headless:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.duration is not None and args.duration <= 0:
        cli.error("--duration must be positive")
    if not 0 <= args.threshold <= 1:
        cli.error("--threshold must be between 0 and 1")
    clock_warning = _linux_clock_slew_warning()
    if clock_warning:
        print(clock_warning, file=sys.stderr)
    if args.headless:
        if args.calibration:
            cli.error(
                "--calibration needs the window; headless output has no decisions"
            )
        if not args.models:
            cli.error("--headless prints detector results; select --models")
        return run_headless(args)
    if args.models or args.replay_capture:
        problem = inference_problem(args)
        if problem:
            cli.error(problem)
    try:
        source = live_app._source_text(args)
        if not args.replay_capture and not args.gateway_port:
            raise ValueError("a gateway USB port is required (--gateway-port)")
    except (OSError, ValueError) as exc:
        cli.error(str(exc))

    try:
        app = qt_application("csi-live")
    except QtUnavailableError as exc:
        print(exc, file=sys.stderr)
        return 2

    if args.camera and LiveCameraRecorder is None:
        cli.error("Optional camera helper is excluded from the public privacy-preserving archive.")
    recorder = LiveCameraRecorder(args.camera) if args.camera else None
    window = EvalLiveWindow(
        args,
        radio_factory=LiveRadio,
        backend_factory=new_backend,
        build_config_fn=build_config,
        inference_problem_text=inference_problem(args),
        source_text=source,
        camera_recorder=recorder,
    )
    with ExitStack() as resources:
        resources.callback(window.shutdown)
        app.aboutToQuit.connect(window.timer.stop)
        window.start()
        window.window.show()
        return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
