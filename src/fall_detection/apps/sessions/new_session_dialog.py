"""Choose a protocol, participant, and optional camera before opening inputs."""

from __future__ import annotations

from pathlib import Path

from PySide6 import QtCore, QtWidgets

from fall_detection.protocol.loader import load_protocol, select_blocks
from fall_detection.recording.layout import DataPaths, SessionMetadata
from fall_detection.recording.plan import continuous_protocol, initial_plan
from fall_detection.recording.runner import NewSession
from fall_detection.recording.video import VideoConfig

CAMERA_HINTS = ("scrcpy", "loopback", "dummy", "android")
"""Words in a V4L2 card name that mark the phone camera (scrcpy into v4l2loopback)."""


def camera_devices(*, simulate: bool = False) -> list[tuple[str, str]]:
    """V4L2 capture devices as ``(path, name)``, phone-like cameras first."""
    found = []
    for device in sorted(Path("/sys/class/video4linux").glob("video*")):
        try:
            name = (device / "name").read_text().strip()
        except OSError:
            name = "camera"
        found.append((f"/dev/{device.name}", name))
    found.sort(key=lambda item: not any(h in item[1].lower() for h in CAMERA_HINTS))
    if simulate:
        found.insert(0, ("test:", "test pattern"))
    return found


from .widgets import ScrollContent, button, label, panel, scroll_panel, status_color

DEFAULT_PROTOCOL = (
    Path(__file__).resolve().parents[4] / "configs/collection/fall_simple.json"
)


class NewSessionDialog(QtWidgets.QDialog):
    """Canceling this form creates no session and opens no hardware."""

    def __init__(self, paths: DataPaths, args, parent=None) -> None:
        super().__init__(parent)
        self.paths = paths
        self.request: NewSession | None = None
        self.protocol = None
        self.loaded_path = None
        self.setWindowTitle("New session")
        self.resize(660, 700)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(label("New session", size=22, bold=True))
        fields = ScrollContent()
        sections = QtWidgets.QVBoxLayout(fields)
        sections.setContentsMargins(0, 0, 0, 0)
        modes, mode_layout = panel()
        mode_layout.addWidget(label("Recording mode", bold=True))
        self.guided = QtWidgets.QRadioButton("Guided protocol")
        self.continuous = QtWidgets.QRadioButton("Continuous non-fall recording")
        choices = QtWidgets.QHBoxLayout()
        choices.addWidget(self.guided)
        choices.addWidget(self.continuous)
        choices.addStretch()
        mode_layout.addLayout(choices)
        sections.addWidget(modes)

        self.guided_fields, guided_layout = panel()
        guided_layout.addWidget(label("The protocol sets the trials and their timing."))
        guided_form = QtWidgets.QFormLayout()
        protocol_row = QtWidgets.QHBoxLayout()
        self.protocol_path = QtWidgets.QLineEdit(str(args.protocol or DEFAULT_PROTOCOL))
        protocol_row.addWidget(self.protocol_path)
        button("Browse…", self.browse, protocol_row)
        protocol_label = QtWidgets.QLabel("&Protocol")
        protocol_label.setBuddy(self.protocol_path)
        guided_form.addRow(protocol_label, protocol_row)
        self.protocol_title = label(bold=True)
        guided_form.addRow("", self.protocol_title)
        self.blocks = QtWidgets.QListWidget()
        self.blocks.setMaximumHeight(104)
        guided_form.addRow("Scenario &blocks", self.blocks)
        guided_layout.addLayout(guided_form)
        self.trial_count = label(bold=True)
        self.protocol_error = label()
        self.protocol_error.setStyleSheet(f"color: {status_color(self, 'error')}")
        self.protocol_error.hide()
        guided_layout.addWidget(self.trial_count)
        guided_layout.addWidget(self.protocol_error)
        sections.addWidget(self.guided_fields)

        self.continuous_fields, continuous_layout = panel()
        continuous_layout.addWidget(
            label("Recording starts automatically when inputs are ready.")
        )
        continuous_form = QtWidgets.QFormLayout()
        self.segment = QtWidgets.QDoubleSpinBox()
        self.segment.setRange(0.1, 3600)
        self.segment.setValue(args.segment_seconds)
        self.segments = QtWidgets.QSpinBox()
        self.segments.setRange(1, 10000)
        self.segments.setValue(args.segments)
        continuous_form.addRow("Seconds per se&gment", self.segment)
        continuous_form.addRow("&Maximum segments", self.segments)
        self.duration = label(bold=True)
        continuous_form.addRow("Planned duration", self.duration)
        continuous_layout.addLayout(continuous_form)
        sections.addWidget(self.continuous_fields)

        shared, shared_layout = panel()
        form = QtWidgets.QFormLayout()
        self.participant = QtWidgets.QLineEdit(args.participant or "")
        self.operator = QtWidgets.QLineEdit()
        self.location = QtWidgets.QLineEdit()
        self.notes = QtWidgets.QPlainTextEdit()
        self.notes.setFixedHeight(50)
        for title, widget in (
            ("P&articipant", self.participant),
            ("Operator", self.operator),
            ("Location", self.location),
            ("Notes", self.notes),
        ):
            form.addRow(title, widget)
        self.camera = QtWidgets.QCheckBox("Record synchronized &video")
        self.camera.setChecked(bool(args.camera))
        self.device = QtWidgets.QComboBox()
        self.device.setEditable(True)
        for path, name in camera_devices(simulate=args.simulate):
            self.device.addItem(f"{path} · {name}", path)
        if args.camera:
            index = self.device.findData(args.camera)
            if index < 0:
                self.device.insertItem(0, args.camera, args.camera)
                index = 0
            self.device.setCurrentIndex(index)
        elif self.device.count() == 0:
            self.device.setEditText("/dev/video0")
        form.addRow(self.camera)
        self.camera_settings = [QtWidgets.QSpinBox() for _ in range(3)]
        video_row = QtWidgets.QHBoxLayout()
        for spin, name, value, maximum in zip(
            self.camera_settings,
            ("Width", "Height", "Frames per second"),
            (args.video_width, args.video_height, args.video_fps),
            (7680, 4320, 120),
            strict=True,
        ):
            spin.setRange(1, maximum)
            spin.setValue(value)
            spin.setAccessibleName(name)
            video_row.addWidget(label(name))
            video_row.addWidget(spin)
        form.addRow("&Device", self.device)
        form.addRow("Video format", video_row)

        def show_video_fields(checked: bool) -> None:
            form.setRowVisible(self.device, checked)
            form.setRowVisible(video_row, checked)

        self.camera.toggled.connect(show_video_fields)
        show_video_fields(self.camera.isChecked())
        shared_layout.addLayout(form)
        sections.addWidget(shared)
        sections.addStretch()
        layout.addWidget(scroll_panel(fields), 1)
        self.error = label()
        self.error.setStyleSheet(f"color: {status_color(self, 'error')}")
        self.error.hide()
        layout.addWidget(self.error)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        self.submit_button = buttons.button(QtWidgets.QDialogButtonBox.Ok)
        self.submit_button.setProperty("primary", True)
        buttons.accepted.connect(self.create_request)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.protocol_path.editingFinished.connect(self.load)
        self.blocks.itemChanged.connect(self.update_trial_count)
        self.segment.valueChanged.connect(self.update_duration)
        self.segments.valueChanged.connect(self.update_duration)
        self.continuous.toggled.connect(self.mode_changed)
        (self.continuous if args.continuous else self.guided).setChecked(True)
        self.mode_changed()
        self.update_duration()
        self.participant.setFocus()

    def device_path(self) -> str:
        """The chosen camera path, also when one was typed in."""
        text = self.device.currentText().strip()
        index = self.device.currentIndex()
        if index >= 0 and text == self.device.itemText(index):
            return str(self.device.itemData(index))
        return text.split(" · ", 1)[0].strip()

    def browse(self) -> None:
        """Choose and validate a protocol file."""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Protocol", str(DEFAULT_PROTOCOL.parent), "JSON (*.json)"
        )
        if path:
            self.protocol_path.setText(path)
            self.load()

    def load(self) -> None:
        """Read protocol definitions without starting a recording."""
        path = self.protocol_path.text()
        if path == self.loaded_path and self.protocol is not None:
            return
        self.loaded_path = path
        self.protocol = None
        self.protocol_title.clear()
        self.blocks.clear()
        try:
            self.protocol = load_protocol(Path(path))
        except (OSError, ValueError) as exc:
            self.protocol_error.setText(str(exc))
            self.protocol_error.show()
        else:
            self.protocol_title.setText(self.protocol.title)
            self.protocol_error.hide()
            blocker = QtCore.QSignalBlocker(self.blocks)
            for block_id, title, scenarios in self.protocol.blocks:
                count = sum(s.repetitions for s in scenarios)
                unit = "trial" if count == 1 else "trials"
                item = QtWidgets.QListWidgetItem(
                    f"{title} · {count} {unit}", self.blocks
                )
                item.setData(QtCore.Qt.UserRole, block_id)
                item.setData(QtCore.Qt.UserRole + 1, count)
                item.setCheckState(QtCore.Qt.Checked)
            del blocker
        self.error.hide()
        self.update_trial_count()

    def checked_blocks(self) -> list[QtWidgets.QListWidgetItem]:
        """Return the scenario block rows included in the guided request."""
        return [
            self.blocks.item(row)
            for row in range(self.blocks.count())
            if self.blocks.item(row).checkState() == QtCore.Qt.Checked
        ]

    def update_trial_count(self) -> None:
        """Summarize the protocol trials in the checked blocks."""
        count = sum(item.data(QtCore.Qt.UserRole + 1) for item in self.checked_blocks())
        self.trial_count.setText(
            f"{count} selected {'trial' if count == 1 else 'trials'}"
        )

    def update_duration(self) -> None:
        """Summarize the duration represented by the segment limits."""
        minutes, seconds = divmod(
            round(self.segment.value() * self.segments.value(), 2), 60
        )
        hours, minutes = divmod(int(minutes), 60)
        parts = []
        if hours:
            parts.append(f"{hours} h")
        if minutes:
            parts.append(f"{minutes} min")
        if seconds or not parts:
            parts.append(f"{seconds:g} s")
        self.duration.setText(" ".join(parts))

    def mode_changed(self) -> None:
        """Show protocol or continuous settings according to mode."""
        continuous = self.continuous.isChecked()
        self.guided_fields.setVisible(not continuous)
        self.continuous_fields.setVisible(continuous)
        self.submit_button.setText(
            "Start continuous recording" if continuous else "Open recording console"
        )
        self.error.hide()
        if not continuous:
            self.load()

    def create_request(self) -> None:
        """Validate the form and return an immutable recording request."""
        try:
            if not self.participant.text().strip():
                raise ValueError("Enter a participant id.")
            continuous = self.continuous.isChecked()
            if continuous:
                protocol = continuous_protocol(
                    self.segment.value(), self.segments.value()
                )
            else:
                self.load()
                if self.protocol is None:
                    raise ValueError("Choose a valid protocol.")
                protocol = select_blocks(
                    self.protocol,
                    [item.data(QtCore.Qt.UserRole) for item in self.checked_blocks()],
                )
            self.request = NewSession(
                self.paths.sessions,
                protocol,
                None if continuous else str(Path(self.protocol_path.text()).resolve()),
                tuple(initial_plan(protocol)),
                SessionMetadata(
                    self.participant.text(),
                    self.operator.text(),
                    self.location.text(),
                    self.notes.toPlainText(),
                ),
                continuous,
                VideoConfig(
                    self.device_path(),
                    *(spin.value() for spin in self.camera_settings),
                )
                if self.camera.isChecked()
                else None,
            )
        except (ValueError, OSError) as exc:
            self.error.setText(str(exc))
            self.error.show()
            return
        self.accept()
