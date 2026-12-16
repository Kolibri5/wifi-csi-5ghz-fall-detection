"""The session library; searching filters loaded rows without rereading data."""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from fall_detection.recording.layout import DataPaths
from fall_detection.recording.library import FORMS, SessionEntry, scan

from .widgets import Jobs, button, label


class LibraryPage(QtWidgets.QWidget):
    """List one row per session with lifecycle-aware actions."""

    action = QtCore.Signal(str, object)

    def __init__(self, paths: DataPaths) -> None:
        super().__init__()
        self.paths = paths
        self.entries: list[SessionEntry] = []
        self.jobs = Jobs(self)
        self.loading = False
        layout = QtWidgets.QVBoxLayout(self)
        header = QtWidgets.QHBoxLayout()
        header.addWidget(label("Sessions", size=24, bold=True))
        header.addStretch()
        self.refresh_button = button("Refresh", self.refresh, header)
        button(
            "New session", lambda: self.action.emit("new", None), header, primary=True
        )
        layout.addLayout(header)
        filters = QtWidgets.QHBoxLayout()
        self.search = QtWidgets.QLineEdit()
        self.search.setPlaceholderText("Search participant, date, or session")
        self.search.setAccessibleName("Search sessions")
        self.search.textChanged.connect(self.filter_rows)
        filters.addWidget(self.search, 1)
        self.form_filter = QtWidgets.QComboBox()
        self.form_filter.setAccessibleName("Session status")
        self.form_filter.addItem("All statuses", None)
        for form in FORMS:
            self.form_filter.addItem(form.capitalize(), form)
        self.form_filter.currentIndexChanged.connect(self.filter_rows)
        filters.addWidget(self.form_filter)
        layout.addLayout(filters)
        self.table = QtWidgets.QTreeWidget()
        self.table.setHeaderLabels(
            [
                "Session / date",
                "State",
                "Participant",
                "Resolved",
                "Falls",
                "Other",
                "Details",
            ]
        )
        self.table.setRootIsDecorated(True)
        self.table.setAlternatingRowColors(True)
        self.table.header().setSectionResizeMode(
            0, QtWidgets.QHeaderView.ResizeToContents
        )
        self.table.header().setSectionResizeMode(6, QtWidgets.QHeaderView.Stretch)
        self.table.itemSelectionChanged.connect(self.update_actions)
        self.table.itemDoubleClicked.connect(self.open_selected)
        layout.addWidget(self.table)
        actions = QtWidgets.QHBoxLayout()
        self.buttons = {}
        for name, text in (
            ("resume", "Resume"),
            ("review", "Review"),
        ):
            self.buttons[name] = button(
                text, lambda _checked=False, n=name: self.invoke(n), actions
            )
        self.more = QtWidgets.QPushButton("More actions")
        menu = QtWidgets.QMenu(self.more)
        for name, text in (
            ("seal", "Seal"),
            ("convert", "Convert legacy"),
            ("discard", "Discard empty"),
        ):
            self.buttons[name] = menu.addAction(
                text, lambda _checked=False, n=name: self.invoke(n)
            )
        self.more.setMenu(menu)
        actions.addWidget(self.more)
        actions.addStretch()
        layout.addLayout(actions)
        self.message = label(str(paths.sessions.resolve()), muted=True)
        layout.addWidget(self.message)
        self.update_actions()

    def selected(self) -> SessionEntry | None:
        """Return the selected session, ignoring date group rows."""
        item = self.table.currentItem()
        return (
            item.data(0, QtCore.Qt.UserRole)
            if item is not None and not item.isHidden()
            else None
        )

    def refresh(self) -> None:
        """Load logs in a background job, preserving the current selection."""
        if self.loading:
            return
        self.loading = True
        self.refresh_button.setEnabled(False)
        self.jobs.start(
            lambda _progress, _cancel: scan(self.paths), self.loaded, self.failed
        )

    def loaded(self, entries: list[SessionEntry]) -> None:
        """Replace rows after a successful scan."""
        selected = self.selected()
        self.entries = entries
        self.table.clear()
        groups = {}
        for entry in entries:
            date = entry.created_utc[:10] or entry.session_id[:8]
            if date not in groups:
                groups[date] = QtWidgets.QTreeWidgetItem(self.table, [date])
                groups[date].setExpanded(True)
            item = QtWidgets.QTreeWidgetItem(
                groups[date],
                [
                    entry.session_id,
                    entry.form.capitalize(),
                    entry.participant_id,
                    f"{entry.resolved}/{entry.planned}",
                    str(entry.accepted_falls),
                    str(entry.accepted - entry.accepted_falls),
                    entry.detail,
                ],
            )
            item.setData(0, QtCore.Qt.UserRole, entry)
            if selected and selected.session_id == entry.session_id:
                self.table.setCurrentItem(item)
        self.loading = False
        self.refresh_button.setEnabled(True)
        self.message.setText(
            f"{len(entries)} sessions · {self.paths.sessions.resolve()}"
        )
        self.filter_rows()

    def failed(self, message: str) -> None:
        """Keep the current library on a scan failure."""
        self.loading = False
        self.refresh_button.setEnabled(True)
        self.message.setText(message)

    def filter_rows(self) -> None:
        """Filter only in-memory rows, without touching the open review."""
        query = self.search.text().strip().casefold()
        form = self.form_filter.currentData()
        for index in range(self.table.topLevelItemCount()):
            group = self.table.topLevelItem(index)
            visible = False
            for row in range(group.childCount()):
                item = group.child(row)
                entry = item.data(0, QtCore.Qt.UserRole)
                match = (form is None or entry.form == form) and (
                    query
                    in f"{group.text(0)} {' '.join(item.text(c) for c in range(7))}".casefold()
                )
                item.setHidden(not match)
                visible |= match
            group.setHidden(not visible)
        self.update_actions()

    def update_actions(self) -> None:
        """Enable only actions valid for the selected session form."""
        entry = self.selected()
        enabled = {
            "resume": entry is not None and entry.resumable,
            "review": entry is not None and entry.reviewable,
            "seal": entry is not None and entry.form == "paused",
            "discard": entry is not None
            and entry.form == "paused"
            and entry.attempts == 0,
            "convert": entry is not None and entry.form == "legacy",
        }
        for name, widget in self.buttons.items():
            widget.setEnabled(enabled[name])
            widget.setVisible(enabled[name])
        self.more.setVisible(
            any(enabled[name] for name in ("seal", "convert", "discard"))
        )

    def invoke(self, name: str) -> None:
        """Request an action for the selected row."""
        entry = self.selected()
        if entry is not None and self.buttons[name].isEnabled():
            self.action.emit(name, entry)

    def open_selected(self, *_args: object) -> None:
        """Review a readable row when double-clicked."""
        self.invoke("review")
