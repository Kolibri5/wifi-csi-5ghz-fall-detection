"""Open one session for recording: radio, camera and engine, in the right order.

A :class:`Runner` owns the recording inputs and flushes them before releasing
the session log, also when starting fails half-way. Windows talk to it through
:meth:`Runner.submit` and receive snapshots through the callback; they never
touch the radio, camera or log themselves.
"""

from __future__ import annotations

import argparse
import logging
import platform
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..protocol.model import CollectionProtocol
from .engine import (
    DisableVideo,
    EngineConfig,
    EngineThread,
    SessionCore,
    Snapshot,
)
from .layout import SessionMetadata, create_session, open_session
from .log import LogWriter
from .plan import PlannedTrial
from .radio_port import RadioPort
from .state import SessionState
from .video import VideoConfig, VideoRecorder

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class NewSession:
    """Everything the operator chose for a new session.

    Attributes:
        sessions_dir: Folder for session folders.
        protocol: Protocol the plan came from.
        protocol_path: File the protocol was loaded from.
        plan: Trials to record.
        metadata: Participant and operator details.
        continuous: Record continuous segments without prompts.
        video: Camera settings, or None for CSI only.
    """

    sessions_dir: Path
    protocol: CollectionProtocol
    protocol_path: str | None
    plan: tuple[PlannedTrial, ...]
    metadata: SessionMetadata
    continuous: bool = False
    video: VideoConfig | None = None


RadioFactory = Callable[[Callable[[], Path], Callable[[str], None]], Any]
"""Builds a radio from ``(journal_root, on_interruption)``; opens no hardware."""


def live_radio_factory(args: argparse.Namespace) -> RadioFactory:
    """Factory for the real gateway radio described by ``args``."""
    from ..radio.live import LiveRadio

    def build(journal_root: Callable[[], Path], on_interruption: Callable[[str], None]):
        return LiveRadio(
            args,
            require_four=True,
            journal_root=journal_root,
            on_interruption=on_interruption,
        )

    return build


def simulated_radio_factory() -> RadioFactory:
    """Factory for :class:`~fall_detection.recording.simulate.SimulatedRadio`."""
    from .simulate import SimulatedRadio

    def build(journal_root: Callable[[], Path], on_interruption: Callable[[str], None]):
        return SimulatedRadio(journal_root, on_interruption=on_interruption)

    return build


def radio_environment(radio: Any) -> dict[str, Any]:
    """Environment of a radio for ``session_created``."""
    if hasattr(radio, "environment"):
        environment = dict(radio.environment())
    else:
        from .simulate import simulated_environment

        environment = simulated_environment()
    environment["host"] = {"name": platform.node(), "python": platform.python_version()}
    return environment


def check_resume_environment(
    recorded: Mapping[str, Any], current: Mapping[str, Any]
) -> None:
    """Refuse to continue a session with different receivers or radio settings.

    Raises:
        ValueError: The receiver map or sensing profile changed.
    """

    def receivers(environment: Mapping[str, Any]) -> dict[str, str]:
        return {
            str(mac).lower(): str(name)
            for mac, name in dict(environment.get("receiver_ids", {})).items()
        }

    if receivers(recorded) != receivers(current):
        raise ValueError(
            "the receivers differ from the ones this session was recorded with"
        )
    for key in ("radio_profile_fingerprint", "gateway_transport_fingerprint"):
        if recorded.get(key) and current.get(key) and recorded[key] != current[key]:
            raise ValueError(
                f"the radio settings changed ({key}); provision the boards as recorded "
                "or start a new session"
            )


class _Relay:
    """Breaks the construction cycle between the radio and its port."""

    def __init__(self) -> None:
        self.target: Callable[[object], None] | None = None

    def __call__(self, message: object) -> None:
        if self.target is not None:
            self.target(message)


class Runner:
    """Inputs and engine of one open session.

    Use :meth:`create` or :meth:`resume`, then :meth:`start`; always
    :meth:`close` afterwards (it is safe after a failed start).
    """

    def __init__(
        self,
        root: Path,
        writer: LogWriter,
        state: SessionState,
        *,
        radio: Any,
        relay: _Relay,
        video_config: VideoConfig | None,
        on_snapshot: Callable[[Snapshot], None],
        resumed: bool,
    ) -> None:
        self.root = root
        self.resumed = resumed
        self.radio = radio
        self.port = RadioPort(radio, relay)
        self.video = (
            VideoRecorder(video_config, root, relay)
            if video_config is not None
            else None
        )
        config = EngineConfig(
            confirmation_required=state.mode == "guided",
            auto=state.mode == "continuous",
        )
        self.core = SessionCore(
            writer, state, config, radio=self.port, video=self.video, disk_path=root
        )
        self.engine = EngineThread(self.core, on_snapshot)
        relay.target = self.engine.submit
        self._started: list[str] = []

    @classmethod
    def create(
        cls,
        request: NewSession,
        radio_factory: RadioFactory,
        on_snapshot: Callable[[Snapshot], None],
        app: Mapping[str, Any] | None = None,
    ) -> Runner:
        """Create the session folder and prepare (not start) its inputs."""
        relay = _Relay()
        holder: dict[str, Path] = {}
        radio = radio_factory(lambda: holder["root"], lambda r: relay(_interrupted(r)))
        environment = radio_environment(radio)
        root, writer, state = create_session(
            request.sessions_dir,
            protocol=request.protocol,
            plan=request.plan,
            metadata=request.metadata,
            environment=environment,
            mode="continuous" if request.continuous else "guided",
            video=request.video.metadata() if request.video else None,
            protocol_path=request.protocol_path,
            app=app,
        )
        holder["root"] = root
        return cls(
            root,
            writer,
            state,
            radio=radio,
            relay=relay,
            video_config=request.video,
            on_snapshot=on_snapshot,
            resumed=False,
        )

    @classmethod
    def resume(
        cls,
        root: Path,
        radio_factory: RadioFactory,
        on_snapshot: Callable[[Snapshot], None],
        *,
        use_camera: bool = True,
    ) -> Runner:
        """Lock a paused session and prepare its inputs as recorded.

        Raises:
            ValueError: The radio differs from the recorded one.
            LogLockedError: Another collector has the session open.
        """
        relay = _Relay()
        root = Path(root)
        radio = radio_factory(lambda: root, lambda r: relay(_interrupted(r)))
        writer, state = open_session(root)
        try:
            check_resume_environment(
                state.created.get("environment", {}), radio_environment(radio)
            )
            video = state.created.get("video")
            config = None
            if use_camera and video:
                keys = ("device", "width", "height", "fps", "segment_seconds", "crf")
                config = VideoConfig(**{k: video[k] for k in keys if k in video})
        except BaseException:
            writer.close()
            raise
        return cls(
            root,
            writer,
            state,
            radio=radio,
            relay=relay,
            video_config=config,
            on_snapshot=on_snapshot,
            resumed=True,
        )

    def start(self) -> None:
        """Open the session in the engine, then start the radio and camera."""
        self.engine.start(resumed=self.resumed)
        self._started.append("engine")
        self._started.append("radio")
        self.port.start()
        if self.video is not None:
            self._started.append("video")
            self.video.start()

    def submit(self, message: object) -> None:
        """Send a command to the engine."""
        self.engine.submit(message)

    def disable_video(self) -> None:
        """Continue without the camera."""
        self.engine.submit(DisableVideo())
        if self.video is not None and "video" in self._started:
            self.video.stop()
            self._started.remove("video")

    def interrupt_simulated_radio(self) -> None:
        """Emulate a radio loss (simulation only)."""
        if hasattr(self.radio, "interrupt"):
            self.radio.interrupt()

    def close(self, progress: Callable[[str], None] | None = None) -> None:
        """Pause attempts, flush inputs, and release the session log.

        Blocks for up to about 20 s; call it from a worker thread.
        """
        report = progress or (lambda _message: None)
        failures = []
        report("Saving the session")
        try:
            if "engine" in self._started:
                if not self.engine.prepare_close():
                    failures.append("the engine did not pause in time")
            else:
                self.core.writer.close()
        except Exception as exc:  # noqa: BLE001 - keep releasing
            failures.append(f"engine: {exc}")
        if "radio" in self._started:
            report("Stopping the radio")
            try:
                self.port.stop()
            except Exception as exc:  # noqa: BLE001
                failures.append(f"radio: {exc}")
        if "video" in self._started and self.video is not None:
            report("Closing the camera recording")
            try:
                self.video.stop()
            except Exception as exc:  # noqa: BLE001
                failures.append(f"camera: {exc}")
        if "engine" in self._started:
            try:
                if not self.engine.close():
                    failures.append("the engine did not stop in time")
            except Exception as exc:  # noqa: BLE001 - keep releasing
                failures.append(f"engine: {exc}")
        self._started.clear()
        if failures:
            LOGGER.error("closing %s: %s", self.root.name, "; ".join(failures))
            raise RuntimeError("; ".join(failures))


def _interrupted(reason: str) -> object:
    from .engine import RadioInterrupted

    return RadioInterrupted(reason)


def wait_until(predicate: Callable[[], bool], timeout: float) -> bool:
    """Poll ``predicate`` until true or ``timeout`` seconds pass (tests, tools)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()
