"""CLI and graphical entry point for recording, reviewing, and sealing sessions."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from fall_detection.radio.settings import add_live_arguments
from fall_detection.recording.layout import DataPaths

DEFAULT_SESSIONS_DIR = Path("data/raw/sessions")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="csi-sessions", description="Record and review CSI sessions."
    )
    parser.add_argument("--sessions-dir", type=Path, default=DEFAULT_SESSIONS_DIR)
    navigation = parser.add_mutually_exclusive_group()
    navigation.add_argument(
        "--new", action="store_true", help="open the new-session form"
    )
    navigation.add_argument("--resume", metavar="ID", help="resume a paused session")
    navigation.add_argument(
        "--review", metavar="ID", help="review a paused or sealed session"
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="use deterministic simulated radios; camera test pattern is test:",
    )
    parser.add_argument("--dark", action="store_true", help="use the dark palette")
    parser.add_argument(
        "--protocol", type=Path, help="protocol preselected in the new-session form"
    )
    parser.add_argument(
        "--participant", help="participant prefilled in the new-session form"
    )
    parser.add_argument(
        "--camera",
        "--video-device",
        metavar="DEVICE",
        help="optional V4L2 camera, e.g. /dev/video0; test: in simulation",
    )
    parser.add_argument("--video-width", type=int, default=1280)
    parser.add_argument("--video-height", type=int, default=720)
    parser.add_argument("--video-fps", type=int, default=30)
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="preselect continuous non-fall recording",
    )
    parser.add_argument("--segment-seconds", type=float, default=60)
    parser.add_argument("--segments", type=int, default=60)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("list", help="list sessions without opening Qt or hardware")
    seal = commands.add_parser("seal", help="archive a paused session")
    seal.add_argument("session_id")
    convert = commands.add_parser(
        "convert-legacy", help="write a separate format-3 archive of a schema-2 session"
    )
    convert.add_argument("source", type=Path)
    convert.add_argument("destination", type=Path)
    add_live_arguments(parser)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run a command or the three-page graphical sessions application."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.segments < 1 or args.segment_seconds <= 0:
        parser.error("segment length and count must be positive")
    paths = DataPaths(args.sessions_dir)
    try:
        if args.command == "seal":
            from fall_detection.recording.library import seal

            print(seal(paths, args.session_id, progress=print))
        elif args.command == "convert-legacy":
            from fall_detection.recording.legacy import convert_to_archive

            convert_to_archive(args.source, args.destination, progress=print)
            print(args.destination)
        elif args.command == "list":
            from fall_detection.recording.library import scan

            for entry in scan(paths):
                print(
                    f"{entry.session_id}  {entry.form:<10} {entry.participant_id:<12} "
                    f"{entry.resolved}/{entry.planned} resolved, {entry.accepted} accepted"
                    + (f"  ({entry.detail})" if entry.detail else "")
                )
        else:
            from fall_detection.apps.common.qt import qt_application

            from .shell import SessionsWindow
            from .widgets import apply_theme

            app = qt_application("csi-sessions")
            apply_theme(app, args.dark)
            window = SessionsWindow(args)
            window.show()
            from PySide6 import QtCore

            QtCore.QTimer.singleShot(0, window.initial_action)
            try:
                return app.exec()
            finally:
                window.shutdown()
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"csi-sessions: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
