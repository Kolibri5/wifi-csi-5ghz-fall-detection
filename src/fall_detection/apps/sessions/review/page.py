"""Session review with cancellable loads and revision-checked autosave."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from fall_detection.recording.layout import DataPaths
from fall_detection.recording.review import (
    INCLUSION,
    METADATA_FIELDS,
    QUALITY,
    AttemptReview,
)

from ..widgets import (
    Jobs,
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
from .loader import load_session, plot_attempt, session_coverage, video_frame
from .timeline import Timeline


class ReviewPage(QtWidgets.QWidget):
    """Review one source; raw recordings are read only and edits autosave outside them."""

    def __init__(self, paths: DataPaths) -> None:
        super().__init__()
        self.paths = paths
        self.jobs = Jobs(self)
        self.save_jobs = Jobs(self)
        self.recorded = self.analysis = self.store = self.document = self.saved = None
        self.attempt = None
        self.attempts = {}
        self.plot_data = None
        self.loading = False
        self.saving = False
        self.save_error = False
        self.undo_stack = []
        self._editing = False
        self._leave_callback = None
        self._generation = 0
        self._plot_job = None
        self._video_job = None
        self._video_target = None
        self._play_started = 0.0
        self._play_cursor = 0.0
        layout = QtWidgets.QVBoxLayout(self)
        self.heading = label("Review", size=22, bold=True)
        layout.addWidget(self.heading)
        self.status = label()
        layout.addWidget(self.status)
        self.tabs = QtWidgets.QTabWidget()
        layout.addWidget(self.tabs, 1)
        attempts = ScrollContent()
        row = QtWidgets.QHBoxLayout(attempts)
        row.setContentsMargins(6, 6, 6, 6)
        self.tabs.addTab(scroll_panel(attempts), "Attempts")
        side_widget, side = panel()
        side_widget.setMinimumWidth(176)
        side_widget.setMaximumWidth(225)
        side.addWidget(label("Attempts", size=12, bold=True))
        self.search = QtWidgets.QLineEdit()
        self.search.setPlaceholderText("Search attempts")
        self.search.setAccessibleName("Filter attempts")
        self.search.textChanged.connect(self.filter_attempts)
        side.addWidget(self.search)
        self.decision_filter = QtWidgets.QComboBox()
        self.decision_filter.addItems(
            [
                "All decisions",
                "accepted",
                "rejected",
                "skipped",
                "invalid",
                "incomplete",
                "undecided",
            ]
        )
        self.decision_filter.setAccessibleName("Recording decision")
        self.decision_filter.currentTextChanged.connect(self.filter_attempts)
        side.addWidget(self.decision_filter)
        self.review_filter = QtWidgets.QComboBox()
        self.review_filter.setAccessibleName("Review state")
        self.review_filter.addItems(["All review states", *INCLUSION])
        self.review_filter.currentTextChanged.connect(self.filter_attempts)
        side.addWidget(self.review_filter)
        self.attempt_list = QtWidgets.QListWidget()
        self.attempt_list.setWordWrap(True)
        self.attempt_list.setAlternatingRowColors(True)
        self.attempt_list.currentItemChanged.connect(self.select_attempt)
        side.addWidget(self.attempt_list, 1)
        row.addWidget(side_widget, 1)
        center_widget, centre = panel()
        center_widget.setMinimumWidth(355)
        self.video = Preview("Select an attempt")
        self.video.setMinimumHeight(130)
        self.video.setMaximumHeight(220)
        centre.addWidget(self.video, 2)
        transport = QtWidgets.QHBoxLayout()
        self.play_button = button("Play", self.toggle_play, transport)
        self.play_button.setEnabled(False)
        self.position = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.position.setAccessibleName("Playback position")
        self.position.setRange(0, 10000)
        self.position.setEnabled(False)
        self.position.valueChanged.connect(
            lambda value: self.timeline.seek(
                value / self.position.maximum() * self.timeline.duration
            )
        )
        transport.addWidget(self.position, 1)
        self.time_label = label("0.0 s")
        transport.addWidget(self.time_label)
        centre.addLayout(transport)
        signals = QtWidgets.QHBoxLayout()
        receiver_label = label("Receiver")
        self.receiver = QtWidgets.QComboBox()
        self.receiver.setAccessibleName("Receiver")
        self.receiver.currentTextChanged.connect(self.redraw)
        signals.addWidget(receiver_label)
        signals.addWidget(self.receiver)
        signals.addStretch()
        self.signal_view = QtWidgets.QComboBox()
        self.signal_view.setAccessibleName("Signal detail")
        self.signal_view.addItems(["CSI amplitude", "RSSI"])
        signals.addWidget(label("Detail"))
        signals.addWidget(self.signal_view)
        centre.addLayout(signals)
        self.timeline = Timeline()
        self.signal_view.currentIndexChanged.connect(
            self.timeline.detail.setCurrentIndex
        )
        self.timeline.cursor_changed.connect(self.seek)
        self.timeline.mark_changed.connect(self.set_mark)
        centre.addWidget(self.timeline, 5)
        row.addWidget(center_widget, 5)
        self.form_box, annotations = panel()
        self.form_box.setMinimumWidth(244)
        self.form_box.setMaximumWidth(270)
        annotations.addWidget(label("Annotations", size=12, bold=True))
        self.save_status = label("All changes saved")
        annotations.addWidget(self.save_status)
        self.reload_button = button("Reload review…", self.reload_review, annotations)
        self.reload_button.hide()
        fields = ScrollContent()
        form = QtWidgets.QFormLayout(fields)
        form.setContentsMargins(0, 0, 4, 0)
        form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        self.recorded_label = label()
        form.addRow("Recorded", self.recorded_label)
        self.corrected_label = QtWidgets.QLineEdit()
        self.corrected_label.setPlaceholderText("Recorded label")
        self.inclusion = QtWidgets.QComboBox()
        self.inclusion.addItems(INCLUSION)
        self.quality = QtWidgets.QComboBox()
        self.quality.addItems(QUALITY)
        self.notes = QtWidgets.QPlainTextEdit()
        self.notes.setFixedHeight(68)
        for title, widget in (
            ("Label", self.corrected_label),
            ("Inclusion", self.inclusion),
            ("Quality", self.quality),
            ("Notes", self.notes),
        ):
            form.addRow(title, widget)
        self.marks_label = label()
        form.addRow(self.marks_label)
        button_row = QtWidgets.QHBoxLayout()
        button(
            "Onset  O",
            lambda: self.set_mark("onset", self.timeline.cursor.value()),
            button_row,
        )
        button(
            "End  Shift+O",
            lambda: self.set_mark("end", self.timeline.cursor.value()),
            button_row,
        )
        form.addRow(button_row)
        form.addRow(button("Clear marks", self.clear_marks))
        form.addRow(button("Undo  Ctrl+Z", self.undo))
        annotations.addWidget(scroll_panel(fields), 1)
        row.addWidget(self.form_box, 1)
        self.form_box.setEnabled(False)
        self.corrected_label.textEdited.connect(self.edit_attempt)
        self.inclusion.currentTextChanged.connect(self.edit_attempt)
        self.quality.currentTextChanged.connect(self.edit_attempt)
        self.notes.textChanged.connect(self.edit_attempt)
        self.save_timer = QtCore.QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.setInterval(350)
        self.save_timer.timeout.connect(self.flush)
        self.play_timer = QtCore.QTimer(self)
        self.play_timer.setInterval(100)
        self.play_timer.timeout.connect(self.play_tick)
        self.shortcuts = []
        for key, callback in (
            ("J", lambda: self.move_attempt(1)),
            ("K", lambda: self.move_attempt(-1)),
            ("I", lambda: self.inclusion.setCurrentText("include")),
            ("X", lambda: self.inclusion.setCurrentText("exclude")),
            ("O", lambda: self.set_mark("onset", self.timeline.cursor.value())),
            ("Shift+O", lambda: self.set_mark("end", self.timeline.cursor.value())),
            ("Ctrl+Z", self.undo),
        ):
            shortcut = QtGui.QShortcut(QtGui.QKeySequence(key), self)
            shortcut.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(callback)
            self.shortcuts.append(shortcut)
        session = ScrollContent()
        self.tabs.addTab(scroll_panel(session), "Session")
        session_layout = QtWidgets.QVBoxLayout(session)
        metadata_box, metadata_layout = panel()
        metadata_layout.addWidget(label("Session metadata", size=12, bold=True))
        self.session_save_status = label("All changes saved")
        metadata_layout.addWidget(self.session_save_status)
        self.session_reload_button = button("Reload review…", self.reload_review)
        metadata_layout.addWidget(
            self.session_reload_button, alignment=QtCore.Qt.AlignLeft
        )
        self.session_reload_button.hide()
        metadata_form = QtWidgets.QFormLayout()
        self.metadata = {}
        for name in METADATA_FIELDS:
            field = QtWidgets.QLineEdit()
            field.editingFinished.connect(lambda n=name: self.edit_metadata(n))
            self.metadata[name] = field
            metadata_form.addRow(name.replace("_", " ").capitalize(), field)
        metadata_layout.addLayout(metadata_form)
        session_layout.addWidget(metadata_box)
        self.coverage_plot = pg.PlotWidget(
            title="Session packet presence · 1 s bins · radio interruptions marked"
        )
        self.coverage_plot.setLabel("bottom", "Time from first packet", units="s")
        self.coverage_plot.setMinimumHeight(140)
        style_plot(self.coverage_plot)
        session_layout.addWidget(self.coverage_plot, 1)
        QtWidgets.QApplication.instance().focusChanged.connect(self.update_shortcuts)
        self.history = QtWidgets.QPlainTextEdit()
        self.history.setReadOnly(True)
        session_layout.addWidget(self.history, 1)

    def update_shortcuts(
        self, _previous: QtWidgets.QWidget | None, focus: QtWidgets.QWidget | None
    ) -> None:
        """Leave normal typing and local undo available in text fields."""
        editing = isinstance(focus, (QtWidgets.QLineEdit, QtWidgets.QPlainTextEdit))
        for shortcut in self.shortcuts:
            shortcut.setEnabled(not editing)

    def load(self, source: Path) -> None:
        """Load a source once; filtering never calls this method."""
        self.jobs.cancel()
        self.play_timer.stop()
        self._generation += 1
        generation = self._generation
        self.loading = True
        self.recorded = self.analysis = self.attempt = None
        self.plot_data = self._video_target = None
        self._plot_job = self._video_job = None
        self.timeline.clear_data()
        self.video.show_message("Select an attempt")
        self.position.setEnabled(False)
        self.position.setValue(0)
        self.time_label.setText("0.0 s")
        self.play_button.setEnabled(False)
        self.play_button.setText("Play")
        self.document = self.saved = self.store = None
        self.undo_stack.clear()
        self.attempt_list.clear()
        self.form_box.setEnabled(False)
        self.save_error = False
        self.set_save_status("All changes saved")
        self.status.setText("Loading session…")
        self.heading.setText(f"Review · {source.name}")
        self.jobs.start(
            lambda progress, cancel: load_session(source, self.paths, progress, cancel),
            lambda result: (
                self.loaded(result) if generation == self._generation else None
            ),
            lambda message: (
                self.failed(message) if generation == self._generation else None
            ),
            lambda message: (
                self.status.setText(message) if generation == self._generation else None
            ),
        )

    def loaded(self, result: tuple) -> None:
        """Publish loaded data and start whole-session coverage in the background."""
        self.recorded, self.analysis, self.store, self.document = result
        self.saved = self.document
        self.attempts = {attempt.key: attempt for attempt in self.recorded.attempts}
        self.loading = False
        self.save_error = False
        count = len(self.recorded.attempts)
        unit = "attempt" if count == 1 else "attempts"
        self.status.setText(
            f"{count} {unit} · Use onset and end to mark observed movement."
        )
        self.heading.setText(
            f"{self.recorded.created.get('participant_id', '')} · {self.recorded.session_id}"
        )
        self._editing = True
        for name, field in self.metadata.items():
            field.setText(
                self.document.metadata.get(name, self.recorded.created.get(name, ""))
            )
        self._editing = False
        self.history.setPlainText(
            "Plan revisions\n"
            + json.dumps(
                [dict(item) for item in self.recorded.state.plan_history],
                indent=2,
                default=str,
            )
            + "\n\nEvents\n"
            + "\n".join(
                f"{e.seq:5d}  {e.utc}  {e.type}  {dict(e.data)}"
                for e in self.recorded.events
            )
        )
        self.populate_attempts()
        analysis = self.analysis
        self.jobs.start(
            lambda _progress, cancel: session_coverage(analysis, cancel),
            self.coverage_loaded,
            self.failed,
        )

    def populate_attempts(self) -> None:
        """Refresh list descriptions from the local review, keeping selection."""
        selected = self.attempt.key if self.attempt else None
        blocker = QtCore.QSignalBlocker(self.attempt_list)
        self.attempt_list.clear()
        for attempt in self.recorded.attempts:
            review = self.document.attempt(attempt.key)
            item = QtWidgets.QListWidgetItem(
                f"{attempt.trial:03d}/{attempt.number:02d} · {review.label or attempt.scenario.activity_label}\n{attempt.status} · {review.inclusion}"
            )
            item.setData(QtCore.Qt.UserRole, attempt.key)
            self.attempt_list.addItem(item)
            if attempt.key == selected:
                self.attempt_list.setCurrentItem(item)
        del blocker
        self.filter_attempts()
        if selected is None and self.attempt_list.count():
            self.attempt_list.setCurrentRow(0)

    def filter_attempts(self) -> None:
        """Filter loaded attempt rows without a session or video reload."""
        if self.recorded is None or self.document is None:
            return
        query = self.search.text().strip().casefold()
        for index in range(self.attempt_list.count()):
            item = self.attempt_list.item(index)
            key = item.data(QtCore.Qt.UserRole)
            attempt = self.attempts[key]
            review = self.document.attempt(key)
            item.setHidden(
                not (
                    query in (item.text() + key).casefold()
                    and (
                        self.decision_filter.currentIndex() == 0
                        or self.decision_filter.currentText() == attempt.status
                    )
                    and (
                        self.review_filter.currentIndex() == 0
                        or self.review_filter.currentText() == review.inclusion
                    )
                )
            )

    def select_attempt(self, item, _previous=None) -> None:
        """Cancel the old attempt load and request signals for the new selection."""
        if item is None or self.recorded is None:
            return
        self.play_timer.stop()
        self.play_button.setText("Play")
        self.play_button.setEnabled(False)
        self.position.setEnabled(False)
        self.timeline.clear_data()
        blocker = QtCore.QSignalBlocker(self.position)
        self.position.setValue(0)
        del blocker
        self.time_label.setText("0.0 s")
        self.attempt = self.attempts[item.data(QtCore.Qt.UserRole)]
        self.form_box.setEnabled(True)
        self.fill_form()
        self.plot_data = None
        if self._plot_job:
            self._plot_job.cancelled.set()
        if self._video_job:
            self._video_job.cancelled.set()
            self._video_job = None
        self.video.show_message("Loading attempt…")
        attempt, analysis = self.attempt, self.analysis
        self._plot_job = self.jobs.start(
            lambda _progress, cancel: plot_attempt(analysis, attempt.key, cancel),
            lambda data: self.plot_loaded(attempt.key, data),
            self.failed,
        )

    def fill_form(self) -> None:
        """Show the local draft without creating another edit."""
        if not self.attempt or not self.document:
            return
        review = self.document.attempt(self.attempt.key)
        self._editing = True
        self.recorded_label.setText(self.attempt.scenario.activity_label)
        self.corrected_label.setText(review.label or "")
        self.inclusion.setCurrentText(review.inclusion)
        self.quality.setCurrentText(review.quality)
        self.notes.setPlainText(review.notes)
        self._editing = False
        self.show_marks(review)

    def plot_loaded(self, key: str, data: dict) -> None:
        """Display only the still-selected attempt's signal result."""
        if not self.attempt or self.attempt.key != key:
            return
        self.plot_data = data
        self.play_button.setEnabled(True)
        self.position.setEnabled(True)
        blocker = QtCore.QSignalBlocker(self.receiver)
        self.receiver.clear()
        self.receiver.addItems(list(data["receivers"]))
        del blocker
        self.redraw()

    def redraw(self) -> None:
        """Change the heatmap receiver while reusing already-loaded signals."""
        if self.plot_data is not None and self.attempt is not None:
            self.timeline.render(
                self.plot_data,
                self.receiver.currentText(),
                self.attempt,
                self.document.attempt(self.attempt.key),
            )

    def edit_attempt(self, *_args) -> None:
        """Stage form edits and debounce their autosave."""
        if self._editing or not self.document or not self.attempt:
            return
        current = self.document.attempt(self.attempt.key)
        self.change_attempt(
            replace(
                current,
                label=self.corrected_label.text().strip() or None,
                inclusion=self.inclusion.currentText(),
                quality=self.quality.currentText(),
                notes=self.notes.toPlainText(),
            )
        )

    def change_attempt(self, review: AttemptReview) -> None:
        """Validate, stage, and track an attempt edit for undo."""
        try:
            review = AttemptReview.from_dict(review.to_dict(), self.attempt.key)
            if review == self.document.attempt(self.attempt.key):
                return
            self.undo_stack.append(self.document)
            self.document = self.document.with_attempt(self.attempt.key, review)
            self.show_marks(review)
            self.populate_attempts()
            self.changed()
        except ValueError as exc:
            if not self.save_error:
                self.set_save_status(str(exc))

    def set_mark(self, name: str, seconds: float) -> None:
        """Set onset/end at the cursor or a dragged timeline line."""
        if not self.attempt or not self.document:
            return
        start = self.attempt.started_ns
        at = min(self.attempt.ended_ns or start, start + int(max(0, seconds) * 1e9))
        current = self.document.attempt(self.attempt.key)
        updated = replace(current, **{f"{name}_ns": at})
        self.change_attempt(updated)
        self.show_marks(self.document.attempt(self.attempt.key))

    def clear_marks(self) -> None:
        """Remove optional onset and end annotations."""
        if self.document and self.attempt:
            self.change_attempt(
                replace(
                    self.document.attempt(self.attempt.key), onset_ns=None, end_ns=None
                )
            )

    def show_marks(self, review: AttemptReview) -> None:
        """Update mark labels and draggable lines."""
        if not self.attempt:
            return
        self.timeline.set_marks(review.onset_ns, review.end_ns, self.attempt.started_ns)
        self.marks_label.setText(
            "\n".join(
                f"{name}: {(at - self.attempt.started_ns) / 1e9:.3f} s"
                if at is not None
                else f"{name}: unmarked"
                for name, at in (("Onset", review.onset_ns), ("End", review.end_ns))
            )
        )

    def edit_metadata(self, name: str) -> None:
        """Stage a session-level correction in the external review."""
        if self._editing or not self.document:
            return
        text = self.metadata[name].text()
        value = None if text == self.recorded.created.get(name, "") else text
        updated = self.document.with_metadata(name, value)
        if updated.body() != self.document.body():
            self.undo_stack.append(self.document)
            self.document = updated
            self.changed()

    def changed(self) -> None:
        """Schedule autosave and show pending state immediately."""
        if not self.save_error:
            if not self.saving:
                self.set_save_status("Changes pending…")
            self.save_timer.start()

    def set_save_status(self, message: str) -> None:
        """Show the same save state beside attempt and session annotations."""
        tone = status_color(self, "error" if self.save_error else "off")
        for status in (self.save_status, self.session_save_status):
            status.setText(message)
            status.setStyleSheet(f"color: {tone}")
        self.reload_button.setVisible(self.save_error)
        self.session_reload_button.setVisible(self.save_error)

    def flush(self) -> None:
        """Save one immutable snapshot; edits made during the write stay pending."""
        self.save_timer.stop()
        if self.saving or self.save_error or self.document is None:
            return
        if self.document.body() == self.saved.body():
            self.set_save_status("All changes saved")
            self.finish_leave()
            return
        self.saving = True
        document, store, base = self.document, self.store, self.saved.revision
        self.set_save_status("Saving…")
        self.save_jobs.start(
            lambda _progress, _cancel: store.save(document, base_revision=base),
            self.saved_document,
            self.save_failed,
        )

    def saved_document(self, document) -> None:
        """Advance save bookkeeping while retaining edits newer than the write."""
        self.saving = False
        self.saved = document
        self.document = replace(
            self.document,
            revision=document.revision,
            updated_at_utc=document.updated_at_utc,
            history=document.history,
            content_sha256=document.content_sha256,
        )
        self.set_save_status(f"Saved · revision {document.revision}")
        if self.document.body() != self.saved.body():
            self.flush()
        else:
            self.finish_leave()

    def save_failed(self, message: str) -> None:
        """Keep local edits visible on a conflict or write error."""
        self.saving = False
        self.save_error = True
        self.set_save_status(f"Save failed\n{message}")
        self._leave_callback = None

    def reload_review(self) -> None:
        """Explicitly discard conflicting local edits and reload the stored review."""
        if not self.store or self.saving:
            return
        answer = QtWidgets.QMessageBox.question(
            self,
            "Reload review",
            "Discard local unsaved edits and load the review from disk?",
        )
        if answer != QtWidgets.QMessageBox.Yes:
            return
        try:
            self.document = self.saved = self.store.load()
            self.save_error = False
            self.undo_stack.clear()
            self.populate_attempts()
            self.fill_form()
            for name, field in self.metadata.items():
                field.setText(
                    self.document.metadata.get(
                        name, self.recorded.created.get(name, "")
                    )
                )
            self.set_save_status("All changes saved")
        except (OSError, ValueError) as exc:
            self.save_failed(str(exc))

    def undo(self) -> None:
        """Undo the last local change and autosave the restored content."""
        if self.document and self.undo_stack:
            previous = self.undo_stack.pop()
            self.document = replace(
                self.document, metadata=previous.metadata, attempts=previous.attempts
            )
            self.fill_form()
            self.populate_attempts()
            for name, field in self.metadata.items():
                field.setText(
                    self.document.metadata.get(
                        name, self.recorded.created.get(name, "")
                    )
                )
            self.changed()

    def leave(self, callback) -> None:
        """Finish pending autosaves before navigating or closing."""
        self.play_timer.stop()
        if self.save_error:
            answer = QtWidgets.QMessageBox.question(
                self,
                "Review not saved",
                "The last review changes could not be saved. Leave anyway and "
                "discard them? Choose No to stay and reload or retry.",
                defaultButton=QtWidgets.QMessageBox.No,
            )
            if answer != QtWidgets.QMessageBox.Yes:
                self.status.setText("Reload the review or retry before leaving.")
                return
            self.save_error = False
            self.document = self.saved
            self.jobs.cancel()
            callback()
            return
        self._leave_callback = callback
        if self.document is None:
            self.finish_leave()
        else:
            self.flush()

    def finish_leave(self) -> None:
        """Cancel stale viewing jobs once all review changes are durable."""
        if self._leave_callback is not None and not self.saving:
            callback, self._leave_callback = self._leave_callback, None
            self.jobs.cancel()
            callback()

    def seek(self, seconds: float) -> None:
        """Sync slider, cursor, and nearest video observation."""
        blocker = QtCore.QSignalBlocker(self.position)
        self.position.setValue(
            round(seconds / max(0.01, self.timeline.duration) * self.position.maximum())
        )
        del blocker
        self.time_label.setText(f"{seconds:.2f} / {self.timeline.duration:.2f} s")
        if not self.attempt or not self.recorded:
            return
        self._video_target = self.attempt.started_ns + int(seconds * 1e9)
        if self._video_job is None:
            self.load_video()

    def load_video(self) -> None:
        """Request at most one decoder at a time and coalesce rapid seeks."""
        if self._video_target is None or self.recorded is None:
            return
        target, recorded, generation = (
            self._video_target,
            self.recorded,
            self._generation,
        )
        self._video_job = self.jobs.start(
            lambda _progress, cancel: video_frame(recorded, target, self.paths, cancel),
            lambda result: self.video_loaded(result, target, generation),
            self.video_failed,
        )

    def video_loaded(self, result, target: int, generation: int) -> None:
        """Display only a current decoder result and service the latest seek."""
        self._video_job = None
        if generation != self._generation:
            return
        if result:
            width, height, rgb, _observed = result
            image = QtGui.QImage(
                rgb, width, height, width * 3, QtGui.QImage.Format_RGB888
            ).copy()
            self.video.show_frame(image)
        else:
            self.video.show_message("No indexed video at this time")
        if self._video_target != target:
            self.load_video()

    def video_failed(self, message: str) -> None:
        """Keep signal review available when an optional clip cannot be decoded."""
        self._video_job = None
        self.video.show_message(f"Video unavailable · {message}")

    def toggle_play(self) -> None:
        """Play or pause along the same host-time axis as CSI."""
        if self.play_timer.isActive():
            self.play_timer.stop()
            self.play_button.setText("Play")
        elif self.attempt:
            self._play_started, self._play_cursor = (
                time.monotonic(),
                self.timeline.cursor.value(),
            )
            self.play_button.setText("Pause")
            self.play_timer.start()

    def play_tick(self) -> None:
        """Advance playback without running decoding on the GUI thread."""
        seconds = self._play_cursor + time.monotonic() - self._play_started
        self.timeline.seek(seconds)
        if seconds >= self.timeline.duration:
            self.play_timer.stop()
            self.play_button.setText("Play")

    def move_attempt(self, step: int) -> None:
        """Move J/K through visible attempts."""
        row = self.attempt_list.currentRow() + step
        while 0 <= row < self.attempt_list.count():
            if not self.attempt_list.item(row).isHidden():
                self.attempt_list.setCurrentRow(row)
                return
            row += step

    def coverage_loaded(self, data: dict) -> None:
        """Plot session-wide presence and radio interruption events."""
        self.coverage_plot.clear()
        for index, (receiver, (times, present)) in enumerate(data["receivers"].items()):
            self.coverage_plot.plot(
                times, index + 0.7 * present, pen=signal_color(self, index)
            )
        self.coverage_plot.getAxis("left").setTicks(
            [[(i, r) for i, r in enumerate(data["receivers"])]]
        )
        if data["origin_ns"]:
            for event in self.recorded.events:
                if event.type == "radio_status" and event.get("state") in (
                    "error",
                    "interrupted",
                ):
                    self.coverage_plot.addItem(
                        pg.InfiniteLine(
                            (event.t_ns - data["origin_ns"]) / 1e9, pen="#c04f4f"
                        )
                    )

    def failed(self, message: str) -> None:
        """Display a background failure without an exception escaping Qt."""
        self.loading = False
        self.status.setText(message)
