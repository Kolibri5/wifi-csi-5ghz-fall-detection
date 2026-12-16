"""Edit the unlocked queue through the recording plan's validated draft API."""

from __future__ import annotations

import json
from pathlib import Path

from PySide6 import QtCore, QtWidgets

from fall_detection.protocol.loader import load_protocol
from fall_detection.recording.plan import (
    EDITABLE_FIELDS,
    Draft,
    adopt_scenario,
    custom_scenario,
    protocol_from_plan,
)
from fall_detection.recording.state import SessionState

from ..widgets import button, label, status_color


class QueueEditor(QtWidgets.QDialog):
    """A local draft; cancel has no effect on the recording."""

    def __init__(self, state: SessionState, parent=None) -> None:
        super().__init__(parent)
        self.state = state
        self.draft = Draft(
            state.plan,
            locked=state.locked_count,
            version=state.plan_version,
            next_trial=state.next_trial,
        )
        self.revision = None
        self.setWindowTitle("Edit queue")
        self.resize(1120, 670)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(label("Edit queue", size=20, bold=True))
        locked = label(
            f"Locked trials: {state.locked_count}. These are the first trials in the queue "
            "that have an attempt or are already resolved. The table shows the remaining trials.",
            muted=True,
        )
        if self.draft.locked:
            locked.setToolTip(
                ", ".join(str(trial.trial) for trial in self.draft.locked)
            )
        layout.addWidget(locked)
        self.table = QtWidgets.QTableWidget(0, len(EDITABLE_FIELDS) + 1)
        self.table.setHorizontalHeaderLabels(
            ["Trial", *[f.replace("_", " ").capitalize() for f in EDITABLE_FIELDS]]
        )
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.table.horizontalHeader().setSectionResizeMode(
            3, QtWidgets.QHeaderView.Stretch
        )
        self.table.itemChanged.connect(self.cell_changed)
        layout.addWidget(self.table)
        actions = QtWidgets.QGridLayout()
        selection = QtWidgets.QHBoxLayout()
        queue = QtWidgets.QHBoxLayout()
        actions.addWidget(label("Selected trials", bold=True), 0, 0)
        actions.addWidget(label("Queue", bold=True), 1, 0)
        actions.addLayout(selection, 0, 1)
        actions.addLayout(queue, 1, 1)
        for text, callback in (
            ("Move up", lambda: self.edit("shift", -1)),
            ("Move down", lambda: self.edit("shift", 1)),
            ("Duplicate", lambda: self.edit("duplicate")),
            ("Remove", lambda: self.edit("remove")),
            ("Bulk edit…", self.bulk),
        ):
            button(text, callback, selection)
        selection.addStretch()
        for text, callback in (
            ("Add from protocol…", self.add_protocol),
            ("New scenario…", self.add_custom),
            ("Save as protocol…", self.save_protocol),
        ):
            button(text, callback, queue)
        queue.addStretch()
        layout.addLayout(actions)
        self.reason = QtWidgets.QLineEdit()
        self.reason.setPlaceholderText("Reason for this queue change")
        reason = QtWidgets.QFormLayout()
        reason.addRow("&Reason", self.reason)
        layout.addLayout(reason)
        self.error = label()
        self.error.setStyleSheet(f"color: {status_color(self, 'error')}")
        layout.addWidget(self.error)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        apply = buttons.button(QtWidgets.QDialogButtonBox.Ok)
        apply.setText("Apply queue changes")
        apply.setProperty("primary", True)
        buttons.accepted.connect(self.commit)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.render()

    def selected(self) -> list[int]:
        """Editable row positions selected by the operator."""
        return sorted(
            {index.row() for index in self.table.selectionModel().selectedRows()}
        )

    def render(self, selected: list[int] | None = None) -> None:
        """Display the draft without feeding changes back as edits."""
        blocker = QtCore.QSignalBlocker(self.table)
        self.table.setRowCount(len(self.draft.rows))
        for row, trial in enumerate(self.draft.rows):
            item = QtWidgets.QTableWidgetItem(
                str(trial.trial) if trial.trial else "New"
            )
            item.setFlags(item.flags() & ~QtCore.Qt.ItemIsEditable)
            self.table.setItem(row, 0, item)
            for column, name in enumerate(EDITABLE_FIELDS, 1):
                self.table.setItem(
                    row, column, QtWidgets.QTableWidgetItem(str(trial.value(name)))
                )
        del blocker
        self.table.clearSelection()
        for row in selected or []:
            for column in range(self.table.columnCount()):
                self.table.item(row, column).setSelected(True)

    def cell_changed(self, item: QtWidgets.QTableWidgetItem) -> None:
        """Validate inline labels, instructions, and timings."""
        if item.column() == 0:
            return
        try:
            self.draft.set_field(
                [item.row()], EDITABLE_FIELDS[item.column() - 1], item.text()
            )
            self.error.clear()
        except ValueError as exc:
            self.error.setText(str(exc))
            self.render([item.row()])

    def edit(self, operation: str, *args: object) -> None:
        """Apply a structural edit and keep the affected rows selected."""
        try:
            result = getattr(self.draft, operation)(self.selected(), *args)
            self.render(result)
            self.error.clear()
        except (ValueError, IndexError) as exc:
            self.error.setText(str(exc))

    def bulk(self) -> None:
        """Set one field on every selected row."""
        rows = self.selected()
        if not rows:
            self.error.setText("Select the trials to change.")
            return
        name, ok = QtWidgets.QInputDialog.getItem(
            self, "Bulk edit", "Field", EDITABLE_FIELDS, editable=False
        )
        if not ok:
            return
        value, ok = QtWidgets.QInputDialog.getText(
            self, "Bulk edit", name.replace("_", " ")
        )
        if ok:
            try:
                self.draft.set_field(rows, name, value)
                self.render(rows)
            except ValueError as exc:
                self.error.setText(str(exc))

    def add_protocol(self) -> None:
        """Import selected scenario definitions from a protocol."""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Add from protocol", "configs/collection", "JSON (*.json)"
        )
        if not path:
            return
        try:
            protocol = load_protocol(Path(path))
            dialog = QtWidgets.QDialog(self)
            dialog.setWindowTitle("Choose scenarios")
            layout = QtWidgets.QVBoxLayout(dialog)
            choices = QtWidgets.QListWidget()
            scenarios = [s for _, _, group in protocol.blocks for s in group]
            for scenario in scenarios:
                item = QtWidgets.QListWidgetItem(scenario.title, choices)
                item.setCheckState(QtCore.Qt.Unchecked)
            layout.addWidget(choices)
            count = QtWidgets.QSpinBox()
            count.setRange(1, 1000)
            layout.addWidget(label("Repetitions of each selected scenario"))
            layout.addWidget(count)
            buttons = QtWidgets.QDialogButtonBox(
                QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
            )
            buttons.accepted.connect(dialog.accept)
            buttons.rejected.connect(dialog.reject)
            layout.addWidget(buttons)
            if dialog.exec() != QtWidgets.QDialog.Accepted:
                return
            added = []
            known = self.draft.known_scenarios()
            for row, scenario in enumerate(scenarios):
                if choices.item(row).checkState() == QtCore.Qt.Checked:
                    adopted = adopt_scenario(
                        scenario,
                        [*known, *added],
                        source_protocol_id=protocol.protocol_id,
                    )
                    added.append(adopted)
            selected = self.selected()
            rows = self.draft.add_scenarios(
                added, count.value(), after=selected[-1] if selected else None
            )
            self.render(rows)
        except (OSError, ValueError) as exc:
            self.error.setText(str(exc))

    def add_custom(self) -> None:
        """Create a scenario with an explicit label, instruction, and timings."""
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("New scenario")
        layout = QtWidgets.QFormLayout(dialog)
        fields = {}
        for name in ("title", "activity_label", "instruction"):
            fields[name] = QtWidgets.QLineEdit()
            layout.addRow(name.replace("_", " ").capitalize(), fields[name])
        for name, default in (
            ("countdown_seconds", 5),
            ("action_seconds", 8),
            ("recovery_seconds", 5),
        ):
            fields[name] = QtWidgets.QDoubleSpinBox()
            fields[name].setRange(0.1 if name == "action_seconds" else 0, 3600)
            fields[name].setValue(default)
            layout.addRow(name.replace("_", " ").capitalize(), fields[name])
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addRow(buttons)
        if dialog.exec() != QtWidgets.QDialog.Accepted:
            return
        try:
            values = {
                name: widget.text()
                if isinstance(widget, QtWidgets.QLineEdit)
                else widget.value()
                for name, widget in fields.items()
            }
            scenario = custom_scenario(
                **values,
                block_id="custom",
                block_title="Custom",
                known=self.draft.known_scenarios(),
            )
            self.render(self.draft.add_scenarios([scenario], 1, after=None))
        except ValueError as exc:
            self.error.setText(str(exc))

    def save_protocol(self) -> None:
        """Save the complete draft as a reusable protocol file."""
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save protocol", "protocol.json", "JSON (*.json)"
        )
        if not path:
            return
        try:
            revision = self.draft.commit()
            protocol = protocol_from_plan(
                [*self.draft.locked, *revision.trials],
                protocol_id=Path(path).stem,
                title=Path(path).stem.replace("_", " "),
                defaults=self.state.created["protocol"]["defaults"],
                derived_from={
                    "session_id": self.state.session_id,
                    "plan_version": revision.base_version,
                },
            )
            Path(path).write_text(json.dumps(dict(protocol.source), indent=2) + "\n")
            self.error.setText(f"Saved {path}")
        except (OSError, ValueError) as exc:
            self.error.setText(str(exc))

    def commit(self) -> None:
        """Build a versioned revision; the engine checks it again on submit."""
        try:
            self.revision = self.draft.commit()
            if self.draft.changed and not self.reason.text().strip():
                raise ValueError("Enter a reason for the change.")
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        self.accept()
