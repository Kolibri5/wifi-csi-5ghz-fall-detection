"""Shared Qt jobs, signal bridge, and presentation tokens for sessions."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

PHASE_COLORS = {
    "countdown": "#b98119",
    "action": "#16865d",
    "recovery": "#3375bc",
    "fault": "#c04f4f",
    "waiting": "#807465",
    "ready": "#6c7686",
    "review": "#7765ac",
    "complete": "#16865d",
    "closed": "#6c7686",
}
STATUS_TONES = {
    "ok": ("#166749", "#79d6ab"),
    "warn": ("#83540e", "#ffcc78"),
    "error": ("#9f303c", "#ff9ca8"),
    "off": ("#4c5e73", "#a9b9cd"),
    "info": ("#285b94", "#8abbff"),
}
PHASE_TONES = {
    "countdown": "warn",
    "action": "ok",
    "recovery": "info",
    "fault": "error",
    "complete": "ok",
}
SIGNAL_COLORS = (
    ("#2b6bae", "#6daeff"),
    ("#aa640e", "#ffb95e"),
    ("#16765a", "#5bd6ab"),
    ("#a14f9e", "#e993dc"),
)


def apply_theme(app: QtWidgets.QApplication, dark: bool = False) -> None:
    """Apply Fusion with a consistent light or dark palette and spacing."""
    app.setStyle("Fusion")
    palette = QtGui.QPalette()
    for role, color in (
        (QtGui.QPalette.Window, "#141c27" if dark else "#edf2f7"),
        (QtGui.QPalette.Base, "#1e2938" if dark else "#ffffff"),
        (QtGui.QPalette.AlternateBase, "#263447" if dark else "#f3f6fa"),
        (QtGui.QPalette.Text, "#edf3fa" if dark else "#182940"),
        (QtGui.QPalette.WindowText, "#edf3fa" if dark else "#182940"),
        (QtGui.QPalette.Button, "#263447" if dark else "#ffffff"),
        (QtGui.QPalette.ButtonText, "#edf3fa" if dark else "#182940"),
        (QtGui.QPalette.Mid, "#52647b" if dark else "#adbccd"),
        (QtGui.QPalette.PlaceholderText, "#a9b9cd" if dark else "#4c5e73"),
        (QtGui.QPalette.Highlight, "#245fb4"),
        (QtGui.QPalette.HighlightedText, "#ffffff"),
    ):
        palette.setColor(role, QtGui.QColor(color))
    for role in (
        QtGui.QPalette.Text,
        QtGui.QPalette.ButtonText,
        QtGui.QPalette.WindowText,
    ):
        palette.setColor(
            QtGui.QPalette.Disabled,
            role,
            QtGui.QColor("#a1afc1" if dark else "#5e6e81"),
        )
    app.setPalette(palette)
    app.setFont(QtGui.QFont("Sans Serif", 10))
    outline = "#405269" if dark else "#a8b8ca"
    focus = "#8abbff" if dark else "#155abe"
    app.setStyleSheet(f"""
        QFrame[panel="true"] {{ background: palette(base); border-radius: 8px; }}
        QScrollArea {{ border: 0; background: transparent; }}
        QSplitter[recordingPanels="true"]::handle:horizontal {{
            background: qlineargradient(x1: 0, y1: 0, x2: 1, y2: 0,
                stop: 0.34 transparent, stop: 0.35 {outline},
                stop: 0.65 {outline}, stop: 0.66 transparent);
        }}
        QSplitter[recordingPanels="true"]::handle:vertical {{
            background: qlineargradient(x1: 0, y1: 0, x2: 0, y2: 1,
                stop: 0.34 transparent, stop: 0.35 {outline},
                stop: 0.65 {outline}, stop: 0.66 transparent);
        }}
        QSplitter[recordingPanels="true"]::handle:hover {{ background: {focus}; }}
        QTabWidget::pane {{
            border: 1px solid {outline}; border-radius: 5px; background: palette(window);
        }}
        QPushButton, QToolButton {{
            background: palette(button); border: 1px solid {outline};
            border-radius: 5px; padding: 5px 10px;
        }}
        QPushButton:hover, QToolButton:hover {{ background: palette(alternate-base); }}
        QPushButton[primary="true"], QToolButton:checked {{
            background: #245fb4; color: white; border-color: #245fb4;
        }}
        QPushButton[primary="true"]:hover {{ background: #1b508f; }}
        QPushButton:disabled, QPushButton[primary="true"]:disabled {{
            background: palette(alternate-base); color: palette(button-text);
            border-color: {outline};
        }}
        QLineEdit, QPlainTextEdit {{
            border: 1px solid {outline}; border-radius: 4px; padding: 4px;
        }}
        QTableWidget, QTreeWidget, QListWidget {{
            border: 1px solid {outline}; border-radius: 4px;
        }}
        QPushButton:focus, QToolButton:focus, QLineEdit:focus, QPlainTextEdit:focus,
        QTableWidget:focus, QTreeWidget:focus, QListWidget:focus {{
            border: 2px solid {focus};
        }}
        QLabel[muted="true"] {{ color: palette(placeholder-text); }}
        QHeaderView::section {{ background: palette(alternate-base); padding: 4px; }}
        QProgressBar {{ min-height: 12px; text-align: center; }}
    """)


def status_color(widget: QtWidgets.QWidget, level: str) -> str:
    """Return a status text color with contrast against the active palette."""
    dark = widget.palette().color(QtGui.QPalette.Window).lightness() < 128
    return STATUS_TONES.get(level, STATUS_TONES["off"])[dark]


def signal_color(widget: QtWidgets.QWidget, index: int) -> str:
    """Return the receiver trace color for the active palette."""
    dark = widget.palette().color(QtGui.QPalette.Window).lightness() < 128
    return SIGNAL_COLORS[index % len(SIGNAL_COLORS)][dark]


def label(
    text: str = "", *, size: int = 10, bold: bool = False, muted: bool = False
) -> QtWidgets.QLabel:
    """Create a wrapping label with a predictable type size."""
    widget = QtWidgets.QLabel(text)
    widget.setWordWrap(True)
    font = widget.font()
    font.setPointSize(size)
    font.setBold(bold)
    widget.setFont(font)
    widget.setTextFormat(QtCore.Qt.PlainText)
    widget.setProperty("muted", muted)
    return widget


def button(
    text: str, callback: Callable, layout: Any = None, *, primary: bool = False
) -> QtWidgets.QPushButton:
    """Create a button and optionally append it to a layout."""
    widget = QtWidgets.QPushButton(text)
    widget.setProperty("primary", primary)
    widget.clicked.connect(callback)
    if layout is not None:
        layout.addWidget(widget)
    return widget


def panel() -> tuple[QtWidgets.QFrame, QtWidgets.QVBoxLayout]:
    """Create a framed section with the shared spacing."""
    frame = QtWidgets.QFrame()
    frame.setProperty("panel", True)
    layout = QtWidgets.QVBoxLayout(frame)
    layout.setContentsMargins(12, 10, 12, 10)
    layout.setSpacing(8)
    return frame, layout


class ScrollContent(QtWidgets.QWidget):
    """Use the minimum wrapped height when a scroll area fits its contents."""

    def heightForWidth(self, width: int) -> int:
        """Fit wrapping text without reserving every child's preferred height."""
        return self.layout().minimumHeightForWidth(width)


def scroll_panel(content: QtWidgets.QWidget) -> QtWidgets.QScrollArea:
    """Allow a panel to scroll whenever its content needs more space."""
    scroll = QtWidgets.QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
    scroll.setWidget(content)
    scroll.viewport().setAutoFillBackground(False)
    content.setAutoFillBackground(False)
    return scroll


def style_plot(plot: Any) -> None:
    """Match PyQtGraph surfaces and axes to the Qt palette."""
    palette = QtWidgets.QApplication.palette()
    ink = palette.color(QtGui.QPalette.Text)
    plot.setBackground(palette.color(QtGui.QPalette.Base))
    for name in ("left", "bottom", "top", "right"):
        axis = plot.getAxis(name)
        axis.setPen(ink)
        axis.setTextPen(ink)
    title = plot.getPlotItem().titleLabel
    if title.text:
        title.setText(title.text, color=ink.name(), size="9pt")


class Preview(QtWidgets.QLabel):
    """Keep the most recent frame fitted when the preview panel resizes."""

    def __init__(self, message: str) -> None:
        super().__init__()
        self._frame = QtGui.QPixmap()
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setWordWrap(True)
        self.setTextFormat(QtCore.Qt.PlainText)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred
        )
        self.setProperty("muted", True)
        self.show_message(message)

    def show_message(self, message: str) -> None:
        """Replace the frame with the current video status."""
        self._frame = QtGui.QPixmap()
        self.setText(message)

    def show_frame(self, image: QtGui.QImage) -> None:
        """Replace the preview with a decoded frame."""
        self._frame = QtGui.QPixmap.fromImage(image)
        self._fit_frame()

    def _fit_frame(self) -> None:
        self.setPixmap(
            self._frame.scaled(
                self.contentsRect().size(),
                QtCore.Qt.KeepAspectRatio,
                QtCore.Qt.SmoothTransformation,
            )
        )

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        """Fit the same frame to the new viewport."""
        super().resizeEvent(event)
        if not self._frame.isNull():
            self._fit_frame()


class Bridge(QtCore.QObject):
    """Cross-thread events delivered to the GUI through queued Qt signals."""

    snapshot = QtCore.Signal(object)


class JobSignals(QtCore.QObject):
    """Completion of one cancellable background job."""

    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    progress = QtCore.Signal(str)
    finished = QtCore.Signal()


class Cancelled(Exception):
    """A background result is no longer needed."""


class Job(QtCore.QRunnable):
    """Run blocking work outside the GUI and suppress cancelled results.

    The operation receives a progress callback and a cancellation event. Long
    operations check the event between native calls; native calls in progress
    finish normally, with their results discarded when cancelled.
    """

    def __init__(self, operation: Callable) -> None:
        super().__init__()
        self.signals = JobSignals()
        self.cancelled = threading.Event()
        self.operation = operation

    def run(self) -> None:
        """Execute and report errors without escaping a Qt callback."""
        try:
            result = self.operation(self.signals.progress.emit, self.cancelled)
            if not self.cancelled.is_set():
                self.signals.done.emit(result)
        except Cancelled:
            pass
        except Exception as exc:  # noqa: BLE001 - worker boundary
            if not self.cancelled.is_set():
                self.signals.failed.emit(str(exc))
        finally:
            self.signals.finished.emit()


class Jobs(QtCore.QObject):
    """Keep workers alive until they finish; never block the GUI on a join."""

    def __init__(self, parent: QtCore.QObject) -> None:
        super().__init__(parent)
        self.active: list[Job] = []
        self.pool = QtCore.QThreadPool.globalInstance()

    def start(
        self,
        operation: Callable,
        done: Callable,
        failed: Callable,
        progress: Callable | None = None,
    ) -> Job:
        """Start one job and connect its callbacks on the GUI thread."""
        job = Job(operation)
        self.active.append(job)
        job.signals.done.connect(done, QtCore.Qt.QueuedConnection)
        job.signals.failed.connect(failed, QtCore.Qt.QueuedConnection)
        if progress is not None:
            job.signals.progress.connect(progress, QtCore.Qt.QueuedConnection)
        job.signals.finished.connect(
            lambda: self.active.remove(job), QtCore.Qt.QueuedConnection
        )
        self.pool.start(job)
        return job

    def cancel(self) -> None:
        """Cancel every outstanding result and request cooperative cancellation."""
        for job in self.active:
            job.cancelled.set()
