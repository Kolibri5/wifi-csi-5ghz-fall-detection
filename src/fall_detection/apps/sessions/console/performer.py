"""Large second-display cues, with safe fallback when that display disappears."""

from __future__ import annotations

import math
import time

from PySide6 import QtCore, QtGui, QtWidgets

from fall_detection.recording.views import PerformerView

from ..widgets import PHASE_TONES, ScrollContent, label, scroll_panel, status_color


class PerformerWindow(QtWidgets.QWidget):
    """Render the performer's immutable view and a local countdown."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("CSI performer")
        self.resize(900, 650)
        self.view: PerformerView | None = None
        self.display: QtGui.QScreen | None = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(36, 36, 36, 36)
        layout.setSpacing(12)
        self.word = label("WAIT", size=64, bold=True)
        self.remaining = label(size=50, bold=True)
        for widget in (self.word, self.remaining):
            widget.setAlignment(QtCore.Qt.AlignCenter)
            layout.addWidget(widget)
        instructions = ScrollContent()
        instruction_layout = QtWidgets.QVBoxLayout(instructions)
        self.title = label(size=21, bold=True, muted=True)
        self.instruction = label(size=26)
        self.setup = label(size=23, bold=True)
        instruction_layout.addStretch()
        for widget in (self.title, self.setup, self.instruction):
            widget.setAlignment(QtCore.Qt.AlignCenter)
            instruction_layout.addWidget(widget)
        instruction_layout.addStretch()
        layout.addWidget(scroll_panel(instructions), 1)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(50)
        QtWidgets.QApplication.instance().screenRemoved.connect(self.screen_removed)

    def present(self) -> None:
        """Use the second screen, or an ordinary window on one display."""
        screens = QtWidgets.QApplication.screens()
        if len(screens) > 1:
            self.display = screens[1]
            self.show()
            self.windowHandle().setScreen(self.display)
            self.setGeometry(self.display.geometry())
            self.showFullScreen()
        else:
            self.display = screens[0] if screens else None
            self.showNormal()
        self.raise_()

    def screen_removed(self, screen: QtGui.QScreen) -> None:
        """Return to a usable window if its external display was removed."""
        if screen == self.display:
            self.display = None
            self.showNormal()
            primary = QtWidgets.QApplication.primaryScreen()
            if primary is not None:
                self.setGeometry(primary.availableGeometry().adjusted(60, 60, -60, -60))

    def render(self, view: PerformerView) -> None:
        """Apply one engine snapshot without changing session state."""
        self.view = view
        self.word.setText(view.word)
        tone = PHASE_TONES.get(view.phase, "off")
        self.word.setStyleSheet(f"color: {status_color(self, tone)}")
        self.title.setText(view.title)
        self.instruction.setText(view.instruction)
        self.setup.setText(view.setup_change or "")
        self.setup.setVisible(bool(view.setup_change))
        self.tick()

    def tick(self) -> None:
        """Count down to the engine's anchored deadline."""
        deadline = self.view.deadline_ns if self.view else None
        self.remaining.setText(
            f"{max(0, math.ceil((deadline - time.monotonic_ns()) / 1e9))} s"
            if deadline
            else ""
        )
        self.remaining.setVisible(deadline is not None)

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        """Escape leaves fullscreen without touching the recording."""
        if event.key() == QtCore.Qt.Key_Escape:
            self.showNormal()
        else:
            super().keyPressEvent(event)
