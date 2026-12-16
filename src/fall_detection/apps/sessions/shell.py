"""The three-page sessions app and staged background recording lifecycle."""

from __future__ import annotations

from pathlib import Path

from PySide6 import QtCore, QtWidgets

from fall_detection.recording.layout import DataPaths, discard
from fall_detection.recording.library import SessionEntry, resolve_source, seal
from fall_detection.recording.runner import (
    Runner,
    live_radio_factory,
    simulated_radio_factory,
)

from .console.page import ConsolePage
from .library_page import LibraryPage
from .new_session_dialog import NewSessionDialog
from .review.page import ReviewPage
from .widgets import Bridge, Jobs, button, label


class SessionsWindow(QtWidgets.QMainWindow):
    """Keep I/O in workers and route all recording mutations to the engine."""

    def __init__(self, args, *, radio_factory=None) -> None:
        super().__init__()
        self.args = args
        self.paths = DataPaths(args.sessions_dir.resolve())
        self.radio_factory = radio_factory or (
            simulated_radio_factory() if args.simulate else live_radio_factory(args)
        )
        self.runner = None
        self.console_live = False
        self.busy = False
        self._quitting = False
        self._allow_close = False
        self.jobs = Jobs(self)
        self.bridge = Bridge(self)
        self.bridge.snapshot.connect(self.snapshot_received, QtCore.Qt.QueuedConnection)
        self.setWindowTitle("CSI sessions")
        self.resize(1280, 720)
        root = QtWidgets.QWidget()
        self.setCentralWidget(root)
        layout = QtWidgets.QVBoxLayout(root)
        top = QtWidgets.QHBoxLayout()
        self.library_button = button("Back to library", self.show_library, top)
        top.addStretch()
        if args.simulate:
            top.addWidget(label("Simulated inputs", bold=True, muted=True))
        self.navigation = QtWidgets.QWidget()
        top.setContentsMargins(0, 0, 0, 0)
        self.navigation.setLayout(top)
        layout.addWidget(self.navigation)
        self.message = label()
        layout.addWidget(self.message)
        self.message.hide()
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        layout.addWidget(self.progress)
        self.pages = QtWidgets.QStackedWidget()
        layout.addWidget(self.pages, 1)
        self.library = LibraryPage(self.paths)
        self.console = ConsolePage()
        self.review = ReviewPage(self.paths)
        for page in (self.library, self.console, self.review):
            self.pages.addWidget(page)
        self.pages.currentChanged.connect(self.update_navigation)
        self.update_navigation()
        self.library.action.connect(self.library_action)
        self.console.close_requested.connect(self.close_session)
        self.console.disable_camera.connect(self.disable_camera)
        self.console.interrupt_requested.connect(self.interrupt_radio)
        self.library.refresh()

    def initial_action(self) -> None:
        """Apply CLI navigation after the window's event loop starts."""
        if self.args.new:
            self.new_session()
        elif self.args.resume or self.args.review:
            try:
                session_id = self.args.resume or self.args.review
                source = resolve_source(self.paths.sessions, session_id)
                if self.args.resume:
                    if not source.is_dir():
                        raise ValueError("A sealed session cannot be resumed.")
                    self.start_runner(root=source)
                else:
                    self.open_review(source)
            except (OSError, ValueError) as exc:
                self.failed(str(exc))

    def set_busy(self, message: str = "") -> None:
        """Show progress while preserving a responsive event loop."""
        self.busy = bool(message)
        self.progress.setVisible(self.busy)
        self.pages.setEnabled(not self.busy)
        self.set_message(message)

    def update_navigation(self) -> None:
        """Only offer library navigation on pages that can use it."""
        reviewing = self.pages.currentWidget() is self.review
        self.library_button.setVisible(reviewing)
        self.navigation.setVisible(reviewing or self.args.simulate)

    def set_message(self, message: str) -> None:
        """Show lifecycle progress or errors when there is something to report."""
        self.message.setText(message)
        self.message.setVisible(bool(message))

    def failed(self, message: str) -> None:
        """Keep failures visible without throwing through a Qt slot."""
        self.set_busy()
        self.set_message(message)
        if self._quitting and self.runner is None:
            self.finish_quit()

    def show_library(self) -> None:
        """Leave review only after autosave and keep active recording visible."""
        if self.busy:
            return
        if self.runner is not None:
            self.set_message("Close the recording session to return to the library.")
            return
        if self.pages.currentWidget() is self.review:
            self.review.leave(self.library_visible)
        else:
            self.library_visible()

    def library_visible(self) -> None:
        """Show and explicitly refresh the library."""
        self.pages.setCurrentWidget(self.library)
        self.library.refresh()

    def new_session(self) -> None:
        """Collect the request before constructing any radio or camera input."""
        if self.busy or self.runner is not None:
            self.set_message("Close the current session before starting another.")
            return
        if self.pages.currentWidget() is self.review:
            self.review.leave(self.new_dialog)
        else:
            self.new_dialog()

    def new_dialog(self) -> None:
        """Open the form, then start only an accepted and validated request."""
        dialog = NewSessionDialog(self.paths, self.args, self)
        if dialog.exec() == QtWidgets.QDialog.Accepted:
            self.start_runner(request=dialog.request)

    def start_runner(self, *, request=None, root: Path | None = None) -> None:
        """Create/resume and start hardware in one worker with failure cleanup."""
        if self.busy or self.runner is not None:
            return
        self.set_busy("Opening the recording session…")
        self.console_live = True
        self.pages.setCurrentWidget(self.console)

        def start(progress, _cancel):
            runner = (
                Runner.resume(root, self.radio_factory, self.bridge.snapshot.emit)
                if root is not None
                else Runner.create(
                    request, self.radio_factory, self.bridge.snapshot.emit
                )
            )
            try:
                progress("Starting radio and camera…")
                runner.start()
            except BaseException:
                runner.close(progress)
                raise
            return runner

        self.jobs.start(start, self.runner_started, self.start_failed, self.set_message)

    def runner_started(self, runner: Runner) -> None:
        """Attach the console after successful background startup."""
        self.runner = runner
        self.console.attach(runner)
        self.set_busy()
        if self._quitting:
            self.close_session()

    def start_failed(self, message: str) -> None:
        """Show a startup error and leave any saved empty session discoverable."""
        self.console_live = False
        self.console.detach()
        self.library_visible()
        self.failed(f"Could not start recording: {message}")

    def snapshot_received(self, snapshot) -> None:
        """Consume snapshots only on Qt's GUI thread, and only for the open session."""
        if not self.console_live:
            return  # a late snapshot from a session that already closed
        if self.runner is None or snapshot.state.session_id == self.runner.root.name:
            self.console.render(snapshot)

    def close_session(self) -> None:
        """Pause inputs in a worker, optionally sealing or discarding afterwards."""
        if self.busy or self.runner is None:
            return
        runner = self.runner
        snapshot = self.console.snapshot
        state = snapshot.state if snapshot else None
        seal_after = False
        discard_after = False
        if state and state.complete:
            unit = "segment" if state.mode == "continuous" else "trial"
            answer = QtWidgets.QMessageBox.question(
                self,
                "Session complete",
                f"Every {unit} is resolved. Seal this session now?",
                defaultButton=QtWidgets.QMessageBox.Yes,
            )
            seal_after = answer == QtWidgets.QMessageBox.Yes
        elif state and not state.attempts:
            answer = QtWidgets.QMessageBox.question(
                self,
                "Empty session",
                "No attempts were recorded. Move this empty session to the recoverable trash?",
                defaultButton=QtWidgets.QMessageBox.No,
            )
            discard_after = answer == QtWidgets.QMessageBox.Yes
        self.set_busy("Saving and closing the session…")
        self.console.timer.stop()

        def stop(progress, _cancel):
            runner.close(progress)
            if seal_after:
                return seal(self.paths, runner.root.name, progress)
            if discard_after:
                return discard(self.paths, runner.root.name)
            return runner.root

        self.jobs.start(stop, self.runner_closed, self.close_failed, self.set_message)

    def runner_closed(self, path: Path) -> None:
        """Return to one library entry after all resources and locks are released."""
        self.runner = None
        self.console_live = False
        self.console.detach()
        self.set_busy()
        self.set_message(f"Saved {path}")
        if self._quitting:
            self.finish_quit()
        else:
            self.library_visible()

    def close_failed(self, message: str) -> None:
        """Keep an incompletely stopped runner available for another close attempt."""
        if self.runner is not None and not self.runner.engine.running:
            self.runner = None
            self.console_live = False
            self.console.detach()
            self.library_visible()
        self._quitting = False
        self.failed(f"Closing session: {message}")

    def disable_camera(self) -> None:
        """Stop optional video in a worker, retaining late segment events."""
        if self.runner is None or self.busy:
            return
        runner = self.runner
        self.set_busy("Closing the camera; continuing with CSI…")
        self.jobs.start(
            lambda _progress, _cancel: runner.disable_video(),
            self.camera_disabled,
            self.failed,
        )

    def camera_disabled(self, _result: object) -> None:
        """Restore recording controls or continue a pending window close."""
        self.set_busy()
        if self._quitting:
            self.close_session()

    def interrupt_radio(self) -> None:
        """Inject a radio interruption only when running the simulator."""
        if self.runner is not None:
            self.runner.interrupt_simulated_radio()

    def library_action(self, action: str, entry: SessionEntry | None) -> None:
        """Dispatch lifecycle actions, keeping all expensive work off the GUI."""
        if self.busy:
            return
        if action == "new":
            self.new_session()
        elif entry is not None:
            if action == "resume":
                self.start_runner(root=entry.path)
            elif action == "review":
                self.open_review(entry.path)
            elif action in ("seal", "discard"):
                self.set_busy(
                    "Sealing session…"
                    if action == "seal"
                    else "Moving empty session to trash…"
                )

                def operation(progress, _cancel):
                    return (
                        seal(self.paths, entry.session_id, progress)
                        if action == "seal"
                        else discard(self.paths, entry.session_id)
                    )

                self.jobs.start(
                    operation, self.lifecycle_done, self.failed, self.set_message
                )
            elif action == "convert":
                self.convert_legacy(entry)

    def lifecycle_done(self, path: Path) -> None:
        """Refresh after a verified archive or recoverable move."""
        self.set_busy()
        self.set_message(f"Saved {path}")
        self.library.refresh()
        if self._quitting:
            self.finish_quit()

    def convert_legacy(self, entry: SessionEntry) -> None:
        """Convert to a separate destination, preserving the selected original."""
        from fall_detection.recording.legacy import convert_to_archive

        default = self.paths.interim / "converted-sessions" / f"{entry.session_id}.zip"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Converted archive (original is preserved)",
            str(default),
            "ZIP (*.zip)",
        )
        if not path:
            return
        destination = Path(path)
        self.set_busy("Converting the legacy session…")

        def operation(progress, _cancel):
            destination.parent.mkdir(parents=True, exist_ok=True)
            convert_to_archive(entry.path, destination, progress=progress)
            return destination

        def converted(archive: Path) -> None:
            self.lifecycle_done(archive)
            if not self._quitting:
                self.open_review(archive)

        self.jobs.start(operation, converted, self.failed, self.set_message)

    def open_review(self, source: Path) -> None:
        """Open one source without any implicit hardware startup."""
        if self.runner is not None or self.busy:
            return
        self.set_message("")
        self.pages.setCurrentWidget(self.review)
        self.review.load(source)

    def closeEvent(self, event) -> None:
        """Keep Qt alive until recording shutdown and review autosave finish."""
        if self._allow_close:
            self.console.performer.close()
            self.console.performer.timer.stop()
            event.accept()
            return
        event.ignore()
        self._quitting = True
        if self.busy:
            self.set_message("Waiting for the current operation before closing…")
        elif self.runner is not None:
            self.close_session()
        elif self.pages.currentWidget() is self.review:
            self.review.leave(self.finish_quit)
        else:
            self.finish_quit()

    def finish_quit(self) -> None:
        """Close after durable work is complete; discard only stale view results."""
        self.library.jobs.cancel()
        self.review.jobs.cancel()
        self._allow_close = True
        self.close()

    def shutdown(self) -> None:
        """Release inputs if an external app quit bypassed the window close flow."""
        self.console.timer.stop()
        self.console.performer.timer.stop()
        self.console.performer.close()
        if self.runner is not None:
            self.runner.close()
            self.runner = None
