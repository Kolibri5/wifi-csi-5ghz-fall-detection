"""Linked CSI plots, phase cues, cursor, and draggable movement marks."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..widgets import (
    PHASE_COLORS,
    PHASE_TONES,
    label,
    signal_color,
    status_color,
    style_plot,
)


class Timeline(QtWidgets.QWidget):
    """Inspect one attempt on a common time axis, in seconds from its start."""

    cursor_changed = QtCore.Signal(float)
    mark_changed = QtCore.Signal(str, float)

    def __init__(self) -> None:
        super().__init__()
        self.duration = 0.0
        self.data = None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        self.phase_key = label()
        self.phase_key.setTextFormat(QtCore.Qt.RichText)
        self.phase_key.hide()
        layout.addWidget(self.phase_key)
        self.motion = pg.PlotWidget(title="Motion · change in mean log magnitude")
        self.motion.addLegend(
            labelTextColor=self.palette().color(QtGui.QPalette.Text),
            colCount=4,
            offset=(10, 3),
        )
        self.amplitude = pg.PlotWidget(title="CSI magnitude · reported slot index")
        self.rssi = pg.PlotWidget(title="RSSI (dBm)")
        self.coverage = pg.PlotWidget(title="Packet presence · 100 ms bins")
        self.plots = [self.motion, self.amplitude, self.rssi, self.coverage]
        self.detail = QtWidgets.QStackedWidget()
        self.detail.addWidget(self.amplitude)
        self.detail.addWidget(self.rssi)
        layout.addWidget(self.motion, 4)
        layout.addWidget(self.detail, 4)
        layout.addWidget(self.coverage, 5)
        self.coverage.setLabel("bottom", "Time from attempt start", units="s")
        for plot in self.plots:
            style_plot(plot)
            plot.setMinimumHeight(76)
            plot.getAxis("left").setWidth(58)
            plot.showGrid(x=True, y=True, alpha=0.15)
            plot.scene().sigMouseClicked.connect(
                lambda event, chart=plot: self.clicked(chart, event)
            )
            if plot is not self.coverage:
                plot.getAxis("bottom").setStyle(showValues=False)
            if plot is not self.motion:
                plot.setXLink(self.motion)
        self.coverage.setMinimumHeight(120)
        self.coverage.getAxis("left").setTickFont(QtGui.QFont("Sans Serif", 8))
        cursor_pen = pg.mkPen("#db4968", width=2)
        self.cursor = pg.InfiniteLine(0, angle=90, movable=True, pen=cursor_pen)
        self.cursor.setZValue(10)
        self.cursor_mirrors = {
            plot: pg.InfiniteLine(0, angle=90, pen=cursor_pen)
            for plot in self.plots[1:]
        }
        for mirror in self.cursor_mirrors.values():
            mirror.setZValue(10)
        self.cursor.sigPositionChanged.connect(self.sync_cursors)
        self.cursor.sigPositionChangeFinished.connect(
            lambda: self.seek(self.cursor.value())
        )
        self.marks = {}
        for name, color in (("onset", "#16865d"), ("end", "#c04f4f")):
            mark = pg.InfiniteLine(
                0,
                angle=90,
                movable=True,
                pen=pg.mkPen(color, width=2, style=QtCore.Qt.DashLine),
                label=name,
            )
            mark.hide()
            mark.sigPositionChangeFinished.connect(
                lambda line, n=name: self.mark_changed.emit(n, float(line.value()))
            )
            self.marks[name] = mark
        self.clear_data()

    def sync_cursors(self) -> None:
        """Keep the cursors in view as the primary cursor moves."""
        for mirror in self.cursor_mirrors.values():
            mirror.setValue(self.cursor.value())

    def clear_data(self) -> None:
        """Clear signal items while keeping cursor and mark objects attached."""
        self.data = None
        self.duration = 0.0
        for plot in self.plots:
            plot.clear()
        self.cursor.setValue(0)
        self.cursor.hide()
        self.motion.addItem(self.cursor, ignoreBounds=True)
        for plot, mirror in self.cursor_mirrors.items():
            plot.addItem(mirror, ignoreBounds=True)
            mirror.hide()
        for mark in self.marks.values():
            self.motion.addItem(mark, ignoreBounds=True)
            mark.hide()
        self.phase_key.hide()

    def render(self, data: dict, receiver: str, attempt, review) -> None:
        """Draw summarized traces and recorded cue intervals."""
        position = self.cursor.value() if self.data is data else 0.0
        self.clear_data()
        self.data = data
        self.duration = max(0.01, (data["end_ns"] - data["start_ns"]) / 1e9)
        for index, (name, values) in enumerate(data["receivers"].items()):
            self.motion.plot(
                values["time"],
                values["motion"],
                pen=pg.mkPen(signal_color(self, index), width=1.3),
                name=name,
            )
        values = data["receivers"].get(receiver)
        if values is not None and values["amplitude"].size:
            image = pg.ImageItem(axisOrder="row-major")
            image.setImage(np.nan_to_num(values["amplitude"]), autoLevels=True)
            image.setColorMap(pg.colormap.get("viridis"))
            times = values["time"]
            image.setRect(
                QtCore.QRectF(
                    float(times[0]),
                    0,
                    max(0.001, float(times[-1] - times[0])),
                    values["amplitude"].shape[0],
                )
            )
            self.amplitude.addItem(image)
            self.rssi.plot(times, values["rssi"], pen=signal_color(self, 0))
        for index, (name, values) in enumerate(data["receivers"].items()):
            time = values["coverage_time"]
            self.coverage.plot(
                time,
                index + 0.7 * values["coverage"],
                pen=pg.mkPen(signal_color(self, index), width=2),
            )
        self.coverage.getAxis("left").setTicks(
            [[(i + 0.35, name) for i, name in enumerate(data["receivers"])]]
        )
        self.coverage.setYRange(-0.4, max(1, len(data["receivers"])) + 0.15, padding=0)
        phases = []
        for index, (phase, start) in enumerate(attempt.phases):
            end = (
                attempt.phases[index + 1][1]
                if index + 1 < len(attempt.phases)
                else attempt.ended_ns
            )
            if end is None:
                continue
            color = pg.mkColor(PHASE_COLORS[phase])
            color.setAlpha(52)
            ink = status_color(self, PHASE_TONES.get(phase, "off"))
            phases.append(f'<span style="color:{ink}">■ {phase.capitalize()}</span>')
            for plot in self.plots:
                region = pg.LinearRegionItem(
                    [
                        (start - attempt.started_ns) / 1e9,
                        (end - attempt.started_ns) / 1e9,
                    ],
                    movable=False,
                    brush=color,
                    pen=pg.mkPen(None),
                )
                region.setZValue(-10)
                plot.addItem(region, ignoreBounds=True)
        if attempt.action_confirmed_ns is not None:
            self.motion.addItem(
                pg.InfiniteLine(
                    (attempt.action_confirmed_ns - attempt.started_ns) / 1e9,
                    pen=pg.mkPen("#b98119", style=QtCore.Qt.DotLine),
                    label="confirmed",
                )
            )
        self.phase_key.setText(" &nbsp; ".join(phases))
        self.phase_key.setVisible(bool(phases))
        self.motion.setXRange(0, self.duration, padding=0.01)
        self.cursor.setBounds((0, self.duration))
        self.cursor.show()
        for mirror in self.cursor_mirrors.values():
            mirror.show()
        self.set_marks(review.onset_ns, review.end_ns, attempt.started_ns)
        self.seek(position)

    def set_marks(
        self, onset_ns: int | None, end_ns: int | None, origin_ns: int
    ) -> None:
        """Update marks after autosave or undo without reloading traces."""
        for name, value in (("onset", onset_ns), ("end", end_ns)):
            mark = self.marks[name]
            mark.setVisible(value is not None and self.data is not None)
            if mark.isVisible() and value is not None:
                mark.setBounds((0, self.duration))
                mark.setValue((value - origin_ns) / 1e9)

    def seek(self, seconds: float) -> None:
        """Move the shared cursor and request the matching video observation."""
        seconds = min(self.duration, max(0, seconds))
        self.cursor.setValue(seconds)
        self.cursor_changed.emit(seconds)

    def clicked(self, plot: pg.PlotWidget, event) -> None:
        """Click a signal to seek the video and cursor."""
        if (
            self.data is not None
            and event.button() == QtCore.Qt.LeftButton
            and plot.plotItem.vb.sceneBoundingRect().contains(event.scenePos())
        ):
            point = plot.plotItem.vb.mapSceneToView(event.scenePos())
            self.seek(point.x())
