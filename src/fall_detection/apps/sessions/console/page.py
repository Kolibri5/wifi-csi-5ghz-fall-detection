"""Operator console; every command and enabled state comes from the engine."""

from __future__ import annotations

import html
import math
import time

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from fall_detection.recording.engine import AddNote, RevisePlan, Snapshot
from fall_detection.recording.views import ConsoleView, console_view, performer_view

from ..widgets import (
    PHASE_TONES,
    Preview,
    ScrollContent,
    button,
    label,
    panel,
    scroll_panel,
    signal_color,
    status_color,
    style_plot,
)
from .performer import PerformerWindow
from .queue_editor import QueueEditor


def _panel_splitter(
    orientation: QtCore.Qt.Orientation, hint: str
) -> QtWidgets.QSplitter:
    splitter = QtWidgets.QSplitter(orientation)
    splitter.setProperty("recordingPanels", True)
    splitter.setHandleWidth(8)
    splitter.setChildrenCollapsible(False)
    splitter.setAccessibleName(hint)
    return splitter


class ConsolePage(QtWidgets.QWidget):
    """Display snapshots, send commands, and keep all blocking work elsewhere."""

    close_requested = QtCore.Signal()
    disable_camera = QtCore.Signal()
    interrupt_requested = QtCore.Signal()

    def __init__(self) -> None:
        super().__init__()
        self.runner = None
        self.snapshot: Snapshot | None = None
        self.view: ConsoleView | None = None
        self.queue_signature = None
        self.preview_ns = 0
        self.dashboard = None
        self.opened_at = self.last_motion_at = 0.0
        self.motion_curves = {}
        self.performer = PerformerWindow()
        layout = QtWidgets.QVBoxLayout(self)
        body = ScrollContent()
        body_layout = QtWidgets.QVBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(8)
        top = QtWidgets.QHBoxLayout()
        self.heading = label("Recording console", size=20, bold=True)
        top.addWidget(self.heading, 1)
        self.elapsed = label(muted=True)
        top.addWidget(self.elapsed)
        self.performer_button = button("Performer screen", self.performer.present, top)
        button("Close session  Ctrl+W", self.close_requested.emit, top)
        body_layout.addLayout(top)
        strip, strip_layout = panel()
        self.health = label()
        self.health.setTextFormat(QtCore.Qt.RichText)
        self.banner = label()
        self.banner.setStyleSheet(f"color: {status_color(self, 'error')}")
        self.banner.hide()
        strip_layout.addWidget(self.health)
        strip_layout.addWidget(self.banner)
        body_layout.addWidget(strip)

        self.columns = _panel_splitter(QtCore.Qt.Horizontal, "Recording columns")
        self.cue_split = _panel_splitter(QtCore.Qt.Vertical, "Cue and live signals")
        self.queue_split = _panel_splitter(QtCore.Qt.Vertical, "Queue and camera")
        self.columns.addWidget(self.cue_split)
        self.columns.addWidget(self.queue_split)
        body_layout.addWidget(self.columns, 1)

        cue_box, cue_layout = panel()
        cue_box.setMinimumHeight(178)
        phase_row = QtWidgets.QHBoxLayout()
        self.phase = label(size=12, bold=True)
        self.phase_timing = label(muted=True)
        self.phase_timing.setWordWrap(False)
        phase_row.addWidget(self.phase, 1)
        phase_row.addWidget(self.phase_timing)
        cue_layout.addLayout(phase_row)
        self.phase_bar = QtWidgets.QProgressBar()
        self.phase_bar.setRange(0, 1000)
        self.phase_bar.setFormat("")
        self.phase_bar.hide()
        cue_layout.addWidget(self.phase_bar)
        cue = ScrollContent()
        cue.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred
        )
        cue_layout_inner = QtWidgets.QVBoxLayout(cue)
        cue_layout_inner.setContentsMargins(0, 0, 4, 0)
        self.title = label(size=20, bold=True)
        self.meta = label(muted=True)
        self.setup = label(bold=True)
        self.instruction = label(size=13)
        for widget in (self.title, self.meta, self.setup, self.instruction):
            cue_layout_inner.addWidget(widget)
        cue_layout_inner.addStretch()
        cue_layout.addWidget(scroll_panel(cue), 1)
        self.cue_split.addWidget(cue_box)

        motion_box, motion_layout = panel()
        motion_header = QtWidgets.QHBoxLayout()
        motion_header.addWidget(label("Live signals", size=12, bold=True), 1)
        self.signal_legend = label()
        self.signal_legend.setTextFormat(QtCore.Qt.RichText)
        self.signal_legend.setWordWrap(False)
        motion_header.addWidget(self.signal_legend)
        motion_layout.addLayout(motion_header)
        self.signal_status = label(muted=True)
        self.signal_status.hide()
        motion_layout.addWidget(self.signal_status)
        self.motion = pg.PlotWidget(title="Motion · change in mean I/Q")
        self.motion.setMinimumHeight(112)
        self.motion.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored
        )
        self.motion.getAxis("left").setTicks([[]])
        self.motion.getAxis("bottom").setLabel("Time before latest sample", units="s")
        style_plot(self.motion)
        motion_layout.addWidget(self.motion, 1)
        self.cue_split.addWidget(motion_box)

        queue_box, queue_layout = panel()
        queue_header = QtWidgets.QHBoxLayout()
        self.queue_heading = label("Trial queue", size=12, bold=True)
        queue_header.addWidget(self.queue_heading, 1)
        self.edit_button = button("Edit queue  E", self.edit_queue, queue_header)
        queue_layout.addLayout(queue_header)
        self.queue = QtWidgets.QTreeWidget()
        self.queue.setHeaderLabels(["Trial", "Activity", "State"])
        self.queue.setAlternatingRowColors(True)
        header = self.queue.header()
        header.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        header.setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeToContents)
        header.setStretchLastSection(False)
        self.queue.setMinimumHeight(104)
        queue_layout.addWidget(self.queue, 1)
        self.queue_split.addWidget(queue_box)

        camera_box, camera_layout = panel()
        camera_header = QtWidgets.QHBoxLayout()
        camera_header.addWidget(label("Camera preview", size=12, bold=True), 1)
        self.no_camera = button(
            "Continue without camera", self.disable_camera.emit, camera_header
        )
        camera_layout.addLayout(camera_header)
        self.camera = Preview("Camera off")
        self.camera.setMinimumHeight(94)
        camera_layout.addWidget(self.camera, 1)
        self.queue_split.addWidget(camera_box)

        self.columns.setSizes([570, 430])
        self.cue_split.setSizes([300, 200])
        self.queue_split.setSizes([250, 200])

        self.details, self.details_layout = panel()
        self.details.hide()
        body_layout.addWidget(self.details)
        self.monitor = scroll_panel(body)
        layout.addWidget(self.monitor, 1)

        self.notice = label(muted=True)
        self.notice.hide()
        layout.addWidget(self.notice)
        footer, footer_layout = panel()
        actions = QtWidgets.QGridLayout()
        footer_layout.addLayout(actions)
        self.primary = button("Start trial", self.primary_action, primary=True)
        self.primary.setFixedSize(160, 48)
        self.primary.setFont(QtGui.QFont("Sans Serif", 13, QtGui.QFont.Bold))
        actions.addWidget(self.primary, 0, 0)
        self.primary_hint = label("Space / PgDn / →", muted=True)
        self.primary_hint.setAlignment(QtCore.Qt.AlignHCenter)
        actions.addWidget(self.primary_hint, 1, 0)
        decision = ScrollContent()
        decision_layout = QtWidgets.QVBoxLayout(decision)
        decision_layout.setContentsMargins(4, 0, 4, 0)
        self.review = label()
        self.coverage_warning = label(bold=True)
        self.coverage_warning.setStyleSheet(f"color: {status_color(self, 'warn')}")
        decision_layout.addWidget(self.review)
        decision_layout.addWidget(self.coverage_warning)
        decision_layout.addStretch()
        review_scroll = scroll_panel(decision)
        review_scroll.setFixedHeight(70)
        review_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        decision.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred
        )
        actions.addWidget(review_scroll, 0, 1, 2, 1)
        actions.setColumnStretch(1, 1)
        controls = QtWidgets.QHBoxLayout()
        self.secondary = [
            button(text, lambda _checked=False, i=i: self.secondary_action(i), controls)
            for i, text in enumerate(("Retry  R", "Skip  S", "Abort  Esc"))
        ]
        actions.addLayout(controls, 0, 2)
        tools = QtWidgets.QHBoxLayout()
        button("Note  N", self.note, tools)
        self.interrupt_button = button(
            "Simulate radio loss", self.interrupt_requested.emit, tools
        )
        self.details_button = QtWidgets.QToolButton()
        self.details_button.setText("Radio details")
        self.details_button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.details_button.setArrowType(QtCore.Qt.RightArrow)
        self.details_button.setCheckable(True)
        self.details_button.toggled.connect(self.toggle_details)
        tools.addWidget(self.details_button)
        actions.addLayout(tools, 1, 2)
        layout.addWidget(footer)
        self.shortcuts = []
        for keys, callback in (
            (["Space", "PgDown", "Right"], self.primary_action),
            (["R", "PgUp", "Left"], lambda: self.secondary_action(0)),
            (["S"], lambda: self.secondary_action(1)),
            (["Esc"], lambda: self.secondary_action(2)),
            (["E"], self.edit_queue),
            (["N"], self.note),
            (["Ctrl+W"], self.close_requested.emit),
        ):
            for key in keys:
                shortcut = QtGui.QShortcut(QtGui.QKeySequence(key), self)
                shortcut.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
                shortcut.setAutoRepeat(False)
                shortcut.activated.connect(callback)
                self.shortcuts.append(shortcut)
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(50)
        self.timer.timeout.connect(self.tick)

    def attach(self, runner) -> None:
        """Attach inputs after background startup succeeded."""
        self.runner = runner
        self.queue_signature = None
        self.preview_ns = 0
        self.opened_at = time.monotonic()
        self.camera.show_message(
            "Waiting for camera" if runner.video is not None else "Camera off"
        )
        self.motion.clear()
        self.motion_curves.clear()
        live = hasattr(runner.radio, "state")
        self.signal_legend.setText(
            " &nbsp; ".join(
                f'<span style="color:{signal_color(self, index)}">● {html.escape(name)}</span>'
                for index, name in enumerate(runner.radio.state.receiver_buffers)
            )
            if live
            else ""
        )
        self.signal_status.setText("Live signal preview unavailable for these inputs.")
        self.signal_status.setVisible(not live)
        self.details_button.setVisible(live)
        if (
            self.view is not None
            and not self.view.continuous
            and len(QtWidgets.QApplication.screens()) > 1
        ):
            self.performer.present()
            self.window().activateWindow()
        self.interrupt_button.setVisible(hasattr(runner.radio, "interrupt"))
        self.timer.start()

    def detach(self) -> None:
        """Release presentation references after the runner has stopped."""
        self.timer.stop()
        self.performer.hide()
        self.runner = None
        self.snapshot = None
        self.view = None
        self.details_button.setChecked(False)
        if self.dashboard is not None:
            self.details_layout.removeWidget(self.dashboard.panel.widget)
            self.dashboard.panel.widget.deleteLater()
            self.dashboard = None

    def render(self, snapshot: Snapshot) -> None:
        """Render immutable view models from the engine's queued signal."""
        self.snapshot = snapshot
        view = self.view = console_view(snapshot)
        unit = "segments" if view.continuous else "trials"
        self.heading.setText(
            f"{view.participant} · {view.resolved}/{view.planned} {unit} resolved"
        )
        self.heading.setToolTip(view.session_id)
        self.render_health(snapshot)
        issue = view.fault or view.blocking.strip()
        self.banner.setText(issue if issue != "Waiting for" else "")
        self.banner.setVisible(bool(self.banner.text()))
        phase = view.phase
        phase_name = self.phase_name(view)
        self.phase.setText(phase_name)
        self.phase.setStyleSheet(
            f"color: {status_color(self, PHASE_TONES.get(phase, 'off'))}"
        )
        self.title.setText(
            "Continuous non-fall recording" if view.continuous else view.title
        )
        if view.continuous:
            segment = f"Segment {view.resolved + 1} of {view.planned}"
            self.meta.setText(segment if view.current_trial is not None else "")
        else:
            self.meta.setText(view.meta)
        self.meta.setVisible(bool(self.meta.text()))
        self.setup.setText(
            f"Before this trial · {view.setup_change}"
            if view.setup_change
            else view.setup
        )
        self.setup.setVisible(not view.continuous and bool(self.setup.text()))
        self.instruction.setText(view.instruction)
        self.instruction.setVisible(not view.continuous and bool(view.instruction))
        self.phase_timing.setVisible(not view.continuous)
        self.phase_timing.setText(
            " · ".join(
                f"{name} {seconds:g} s"
                for name, seconds in zip(
                    ("Countdown", "Action", "Recovery"),
                    view.phase_durations,
                    strict=True,
                )
                if seconds > 0
            )
        )
        video = snapshot.runtime.video
        self.no_camera.setVisible(video.level != "off")
        self.no_camera.setEnabled(video.level != "off")
        if video.level == "off":
            self.camera.show_message("Camera off")
        elif not video.usable:
            self.camera.show_message(video.detail.capitalize())
        primary = view.primary
        show_primary = primary is not None and not view.continuous
        self.primary.setVisible(show_primary)
        self.primary_hint.setVisible(show_primary)
        if primary is not None:
            self.primary.setText(primary.label)
            self.primary.setEnabled(primary.enabled)
        for widget, model in zip(self.secondary, view.secondary, strict=True):
            name = f"{model.label} segment" if view.continuous else model.label
            widget.setText(f"{name}  {model.key}")
            widget.setEnabled(model.enabled)
        self.edit_button.setVisible(not view.continuous)
        self.edit_button.setEnabled(view.can_edit_plan)
        if view.review and not view.continuous:
            review = view.review
            coverage = " · ".join(f"{r} {c:.0%}" for r, c in review.coverage)
            confirmed = (
                f" · confirmed at {review.confirmed_after_s:.2f} s"
                if review.confirmed_after_s is not None
                else ""
            )
            self.review.setText(
                f"{review.outcome.capitalize()} · {review.duration_s:.1f} s{confirmed}\n"
                + ("Measuring coverage…" if review.measuring else coverage)
            )
            warnings = [
                warning for warning in (review.reason, *review.warnings) if warning
            ]
            if review.accept_armed:
                warnings.insert(0, "Press Accept again to keep this attempt.")
            self.coverage_warning.setText("\n".join(warnings))
        else:
            self.review.clear()
            self.coverage_warning.clear()
        self.review.setVisible(bool(self.review.text()))
        self.coverage_warning.setVisible(bool(self.coverage_warning.text()))
        message = view.message
        if message.startswith("press Accept again"):
            message = ""
        self.notice.setText(message)
        self.notice.setVisible(bool(message))
        self.queue_heading.setText(
            "Segment queue" if view.continuous else "Trial queue"
        )
        self.queue.headerItem().setText(0, "Segment" if view.continuous else "Trial")
        signature = (
            view.continuous,
            tuple(
                (
                    r.trial,
                    r.title,
                    r.repetition,
                    r.status,
                    r.stage,
                    r.attempts,
                    r.setup_change,
                )
                for r in view.queue
            ),
        )
        if signature != self.queue_signature:
            self.queue_signature = signature
            self.queue.clear()
            group = self.queue.invisibleRootItem()
            stage = None
            for row in view.queue:
                if not view.continuous and row.stage != stage:
                    stage = row.stage
                    group = QtWidgets.QTreeWidgetItem(self.queue, ["", stage])
                    group.setToolTip(1, stage)
                    group.setExpanded(True)
                activity = (
                    row.title if view.continuous else f"{row.title} · r{row.repetition}"
                )
                item = QtWidgets.QTreeWidgetItem(
                    group, [str(row.trial), activity, row.status.capitalize()]
                )
                item.setToolTip(
                    1, "\n".join(filter(None, (activity, row.setup_change)))
                )
                if row.status == "current":
                    self.queue.setCurrentItem(item)
                    self.queue.scrollToItem(item)
        self.performer_button.setVisible(not view.continuous)
        if not view.continuous:
            self.performer.render(performer_view(snapshot))
        self.tick()

    def render_health(self, snapshot: Snapshot) -> None:
        """Show current readiness with details in the tooltip and blocking message."""
        runtime = snapshot.runtime
        levels = {
            "ok": "ready",
            "warn": "warning",
            "error": "unavailable",
            "off": "off",
        }
        inputs = (
            ("Radio", runtime.radio),
            ("Camera", runtime.video),
            ("Disk", runtime.disk),
        )
        self.health.setText(
            "&nbsp;&nbsp; · &nbsp;&nbsp;".join(
                f'<span style="color:{status_color(self, health.level)}">● {name} '
                f"{levels[health.level]}</span>"
                for name, health in inputs
            )
        )
        details = [f"{name} · {health.detail}" for name, health in inputs]
        details.extend(f"{name} · {detail}" for name, _, detail in runtime.radio.items)
        self.health.setToolTip("<br>".join(html.escape(detail) for detail in details))

    @staticmethod
    def phase_name(view: ConsoleView) -> str:
        """Format the active phase for the operator's recording mode."""
        phase = view.phase
        if view.continuous:
            return {
                "waiting": "Waiting for inputs",
                "ready": "Starting automatically",
                "action": "Recording segment",
                "review": "Finishing segment",
                "complete": "Recording complete",
            }.get(phase, phase.capitalize())
        return "Review attempt" if phase == "review" else phase.capitalize()

    def primary_action(self) -> None:
        """Send the current primary command, if allowed."""
        if (
            self.runner
            and self.view
            and self.view.primary
            and self.view.primary.enabled
        ):
            self.runner.submit(self.view.primary.command())

    def secondary_action(self, index: int) -> None:
        """Send a retry, skip, or abort command, if allowed."""
        if self.runner and self.view and self.view.secondary[index].enabled:
            self.runner.submit(self.view.secondary[index].command())

    def edit_queue(self) -> None:
        """Submit a versioned queue revision from a local draft."""
        if not self.snapshot or not self.runner or not self.view.can_edit_plan:
            return
        dialog = QueueEditor(self.snapshot.state, self)
        if dialog.exec() == QtWidgets.QDialog.Accepted and dialog.draft.changed:
            self.runner.submit(
                RevisePlan(dialog.revision, dialog.reason.text().strip())
            )

    def note(self) -> None:
        """Attach an operator note through the engine."""
        if not self.runner:
            return
        text, ok = QtWidgets.QInputDialog.getMultiLineText(self, "Session note", "Note")
        if ok and text.strip():
            self.runner.submit(AddNote(text.strip()))

    def toggle_details(self, visible: bool) -> None:
        """Create the existing radio dashboard only when it is requested."""
        if (
            visible
            and self.dashboard is None
            and self.runner
            and hasattr(self.runner.radio, "state")
        ):
            try:
                from fall_detection.apps.common.live import LiveDashboard

                self.dashboard = LiveDashboard(self.runner.radio, fps=10)
                self.details_layout.addWidget(self.dashboard.panel.widget)
                for plot in self.dashboard.panel.widget.findChildren(pg.PlotWidget):
                    style_plot(plot)
            except Exception as exc:  # noqa: BLE001 - Qt boundary
                self.notice.setText(f"Radio details: {exc}")
                self.notice.show()
        self.details_button.setArrowType(
            QtCore.Qt.DownArrow if visible else QtCore.Qt.RightArrow
        )
        self.details.setVisible(visible and self.dashboard is not None)
        if self.details.isVisible():
            QtCore.QTimer.singleShot(
                0, self.details, lambda: self.monitor.ensureWidgetVisible(self.details)
            )
        elif not visible:
            self.monitor.verticalScrollBar().setValue(0)

    def tick(self) -> None:
        """Animate deadlines and input previews without advancing the engine."""
        if self.view:
            remaining = (
                max(0, (self.view.deadline_ns - time.monotonic_ns()) / 1e9)
                if self.view.deadline_ns
                else None
            )
            self.phase_bar.setFormat(
                f"{math.ceil(remaining)} s remaining" if remaining is not None else ""
            )
            self.phase_bar.setVisible(remaining is not None)
            duration = (
                (self.view.deadline_ns - self.view.phase_started_ns) / 1e9
                if self.view.deadline_ns and self.view.phase_started_ns
                else 0
            )
            self.phase_bar.setValue(
                int(1000 * max(0, min(1, 1 - remaining / duration)))
                if duration and remaining is not None
                else 0
            )
        if not self.runner:
            return
        now = time.monotonic()
        elapsed = int(now - self.opened_at)
        self.elapsed.setText(
            f"{elapsed // 3600:02d}:{elapsed // 60 % 60:02d}:{elapsed % 60:02d}"
        )
        try:
            if (
                not self.signal_status.isVisible()
                and self.motion.isVisible()
                and now - self.last_motion_at >= 0.25
            ):
                self.last_motion_at = now
                self.refresh_motion()
            if (
                self.runner.video is not None
                and self.snapshot is not None
                and self.snapshot.runtime.video.level in ("ok", "warn")
            ):
                frame = self.runner.video.latest_preview(self.preview_ns)
                if frame:
                    self.preview_ns = frame.observed_ns
                    image = QtGui.QImage(
                        frame.rgb,
                        frame.width,
                        frame.height,
                        frame.width * 3,
                        QtGui.QImage.Format_RGB888,
                    ).copy()
                    self.camera.show_frame(image)
            if self.dashboard and self.details_button.isChecked():
                self.dashboard.refresh()
        except Exception as exc:  # noqa: BLE001 - input preview cannot break controls
            self.notice.setText(str(exc))
            self.notice.show()

    def refresh_motion(self) -> None:
        """Draw bounded scalar traces from the existing rolling receiver buffers."""
        if self.runner is None or not self.runner.radio.preview_ready:
            return
        for index, (name, buffer) in enumerate(
            self.runner.radio.state.receiver_buffers.items()
        ):
            curve = self.motion_curves.get(name)
            if curve is None:
                curve = self.motion.plot(
                    pen=pg.mkPen(signal_color(self, index), width=1.2), name=name
                )
                self.motion_curves[name] = curve
            current = buffer.monitor_snapshot(seconds=3, max_points=150)
            if len(current.timestamps) < 2:
                curve.clear()
                continue
            time_s = np.asarray(current.timestamps[1:]) - current.timestamps[-1]
            motion = np.hypot(np.diff(current.mean_i), np.diff(current.mean_q))
            curve.setData(time_s, motion)
