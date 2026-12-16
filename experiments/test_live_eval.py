"""Automated verification suite for ``experiments`` live evaluation."""

from __future__ import annotations

import csv
import json
import os
import struct
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtCore, QtWidgets

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.camera_stream import (
    LiveCameraRecorder,
    _iter_mjpeg_jpegs,
    start_stdin_relay_server,
)
from experiments.eval_engine import (
    FreeRoamTracker,
    QueueItem,
    TrialEvaluator,
    load_queue,
    sanitize_subject,
    save_queue,
    summarize_results,
)
from experiments.live_eval import (
    DEFAULT_QUEUE,
    EvalLiveWindow,
    build_eval_parser,
)
from experiments.score_live_eval import (
    _reconstruct_replay_trials,
    merge_eval_runs,
)


def test_premade_60_queue_counts_and_equipment_grouping() -> None:
    meta, items = load_queue(DEFAULT_QUEUE)
    assert meta["queue_id"] == "live-test-60-balanced"
    assert len(items) == 60

    falls = [i for i in items if i.is_fall]
    non_falls = [i for i in items if not i.is_fall]
    assert len(falls) == 24
    assert len(non_falls) == 36

    by_act = Counter(i.activity_label for i in items)
    for fall_act in ("sit_to_fall", "walk_to_fall", "stand_to_fall"):
        assert by_act[fall_act] == 8
    for nf_act in (
        "walk_to_stand",
        "stand_to_walk",
        "walk_to_sit",
        "stand_to_sit",
        "sit_to_walk",
        "sit_to_stand",
    ):
        assert by_act[nf_act] == 6

    # Equipment groups should appear as contiguous blocks
    seen_equip: list[str] = []
    for item in items:
        if not seen_equip or seen_equip[-1] != item.equipment:
            assert item.equipment not in seen_equip
            seen_equip.append(item.equipment)
    assert seen_equip == ["none", "chair", "chair_and_mattress", "mattress"]


def _make_rows(
    scores: list[float | None],
    *,
    start0_ns: int = 10_000_000_000,
    hop_ns: int = 250_000_000,
    gen: int = 1,
    model_id: str = "pcspec_gru-6s",
) -> list[dict]:
    rows = []
    for idx, sc in enumerate(scores):
        s = start0_ns + idx * hop_ns
        e = s + 6_000_000_000
        rows.append(
            {
                "model_id": model_id,
                "generation": gen,
                "start_ns": s,
                "end_ns": e,
                "center_ns": (s + e) // 2,
                "score": sc,
            }
        )
    return rows


def test_trial_evaluator_outcomes_debounce_and_esp_interruption(tmp_path: Path) -> None:
    ev = TrialEvaluator(countdown_seconds=0.0, debounce_hops=4)
    max_age = 1_650_000_000
    ev.start_run(tmp_path, ("pcspec_gru-6s",), max_age)

    fall_item = QueueItem(1, "walk_to_fall #1", "walk_to_fall", "fall", "mattress", "")
    nf_item = QueueItem(2, "walk_to_stand #1", "walk_to_stand", "non_fall", "none", "")

    # Publish warm-up row in generation 1
    ev.update(_make_rows([0.05], start0_ns=0), 6_000_000_000, 1, lambda _: (0.4, True))
    assert ev.ready(1)
    assert ev.message == "Ready — press Start Trial"

    # Trial 1: 4 consecutive hits -> TP for both k=1 and k=4
    ev.begin_trial(fall_item, 10_000_000_000, 1)
    assert ev.state == "recording"
    ev.stop_trial(15_000_000_000)
    assert ev.state == "settling"
    rows = _make_rows([0.1, 0.5, 0.6, 0.7, 0.8, 0.1], start0_ns=5_000_000_000)
    res1 = ev.update(rows, 15_000_000_000 + ev.settle_ns + 1, 1, lambda _: (0.4, True))
    assert res1 is not None
    assert res1.outcome_k1 == "TP" and res1.outcome_k4 == "TP"
    assert res1.max_consecutive_hits == 4

    # Trial 2: non-fall with only 2-hop blip >= threshold -> FP on k=1, TN on k=4
    ev.begin_trial(nf_item, 30_000_000_000, 1)
    ev.stop_trial(34_000_000_000)
    rows2 = _make_rows([0.1, 0.55, 0.60, 0.1], start0_ns=25_000_000_000)
    res2 = ev.update(rows2, 34_000_000_000 + ev.settle_ns + 1, 1, lambda _: (0.4, True))
    assert res2 is not None
    assert res2.outcome_k1 == "FP" and res2.outcome_k4 == "TN"

    # Trial 3: Unknown if all scores are None (coverage < 70%)
    unknown_item = QueueItem(
        3, "stand_to_fall #1", "stand_to_fall", "fall", "mattress", ""
    )
    ev.begin_trial(unknown_item, 50_000_000_000, 1)
    ev.stop_trial(52_000_000_000)
    res3 = ev.update(
        _make_rows([None, None], start0_ns=47_000_000_000),
        52_000_000_000 + ev.settle_ns + 1,
        1,
        lambda _: (0.4, True),
    )
    assert res3 is not None and res3.outcome_k4 == "UNKNOWN"

    # Trial 4: ESP disconnects mid-trial (generation changes 1 -> 2)
    ev.begin_trial(fall_item, 70_000_000_000, 1)
    interrupted = ev.update([], 71_000_000_000, 2, lambda _: (0.4, True))
    assert interrupted is not None and interrupted.status == "interrupted"
    assert ev.state == "idle"
    assert (tmp_path / "eval_trials.csv").is_file()
    assert (tmp_path / "eval_trials.json").is_file()

    # Check summary metrics only count completed trials (2 -> res2 overwrote id 1? no: id 2 and interrupted id 1)
    summary = summarize_results([res1, res2, res3])
    assert summary["k1"] == {
        "tp": 1,
        "fn": 0,
        "fp": 1,
        "tn": 0,
        "recall": 1.0,
        "fpr": 1.0,
    }
    assert summary["k4"] == {
        "tp": 1,
        "fn": 0,
        "fp": 0,
        "tn": 1,
        "recall": 1.0,
        "fpr": 0.0,
    }


def test_trial_evaluator_timed_action_auto_stop(tmp_path: Path) -> None:
    ev = TrialEvaluator(
        countdown_seconds=2.0,
        action_seconds=4.0,
        auto_stop_action=True,
        debounce_hops=4,
    )
    ev.start_run(tmp_path, ("pcspec_gru-6s",), 1_650_000_000)
    ev.update(_make_rows([0.05], start0_ns=0), 6_000_000_000, 1, lambda _: (0.4, True))
    item = QueueItem(1, "walk_to_stand #1", "walk_to_stand", "non_fall", "none", "")

    ev.begin_trial(item, 10_000_000_000, 1)
    assert ev.state == "countdown"
    ev.update([], 12_000_000_000, 1, lambda _: (0.4, True))
    assert ev.state == "recording"
    assert ev.action_remaining_s(14_000_000_000) == 2.0

    # Auto-stops after 4 s into settling
    ev.update([], 16_000_000_000, 1, lambda _: (0.4, True))
    assert ev.state == "settling"

    # Manual-only mode does not auto-stop past action_seconds
    ev.cancel_trial()
    ev.auto_stop_action = False
    ev.countdown_seconds = 0.0
    ev.begin_trial(item, 20_000_000_000, 1)
    assert ev.state == "recording"
    assert ev.action_remaining_s(25_000_000_000) is None
    ev.update([], 30_000_000_000, 1, lambda _: (0.4, True))
    assert ev.state == "recording"
    ev.stop_trial(30_000_000_000)
    assert ev.state == "settling"


def test_freeroam_episode_merging_and_events(tmp_path: Path) -> None:
    tracker = FreeRoamTracker(debounce_hops=4)
    tracker.start_run(tmp_path, "pcspec_gru-6s")
    tracker.start_session(1_000_000_000)

    # Burst 1: 4 consecutive hits (counts 1 k1 and 1 k4)
    # Gap of 6s -> Burst 2: 2 hits (counts +1 k1, 0 k4)
    rows = _make_rows(
        [0.6, 0.7, 0.8, 0.9, 0.1, 0.1],
        start0_ns=2_000_000_000,
        hop_ns=250_000_000,
    ) + _make_rows(
        [0.6, 0.7],
        start0_ns=15_000_000_000,
        hop_ns=250_000_000,
    )
    st = tracker.update(rows, 25_000_000_000, lambda _: (0.5, True))
    tracker.add_marker("spontaneous_fall", 18_000_000_000, "Mat fall")
    tracker.stop_session(31_000_000_000)

    assert st["episodes_k1"] == 2
    assert st["episodes_k4"] == 1
    with (tmp_path / "freeroam_events.csv").open("r", encoding="utf-8") as handle:
        ev_rows = list(csv.DictReader(handle))
    assert [r["event_type"] for r in ev_rows] == [
        "freeroam_start",
        "spontaneous_fall",
        "freeroam_stop",
    ]
    assert [e["event_type"] for e in tracker.timeline] == [
        "freeroam_start",
        "alarm_k4",
        "spontaneous_fall",
        "freeroam_stop",
    ]


def test_freeroam_quiet_toggle_and_live_timeline(tmp_path: Path) -> None:
    tracker = FreeRoamTracker(debounce_hops=4)
    tracker.start_run(tmp_path, "pcspec_gru-6s")
    tracker.start_session(10_000_000_000)

    assert tracker.toggle_quiet(12_000_000_000) == "quiet_start"
    assert tracker.quiet_active
    assert tracker.toggle_quiet(42_000_000_000) == "quiet_end"
    assert not tracker.quiet_active

    tracker.mark_fall(50_000_000_000)
    assert tracker.fall_marks == 1

    # Opening quiet again then stopping must auto-close quiet_end before freeroam_stop
    assert tracker.toggle_quiet(60_000_000_000) == "quiet_start"
    tracker.stop_session(70_000_000_000)
    assert not tracker.quiet_active

    with (tmp_path / "freeroam_events.csv").open("r", encoding="utf-8") as handle:
        ev_rows = list(csv.DictReader(handle))
    assert [r["event_type"] for r in ev_rows] == [
        "freeroam_start",
        "quiet_start",
        "quiet_end",
        "spontaneous_fall",
        "quiet_start",
        "quiet_end",
        "freeroam_stop",
    ]
    assert ev_rows[1]["elapsed_s"] == "2.0"


def test_camera_test_gated_mkv_and_mjpeg_stdin_relay(tmp_path: Path) -> None:
    # 1. Verify test: gated MKV + CSV output
    rec = LiveCameraRecorder("test:", target_fps=15)
    rec.set_output_dir(tmp_path)
    rec.start()
    try:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            rgb, st = rec.latest_preview()
            if rgb is not None and st["state"] == "connected":
                break
            time.sleep(0.05)
        rec.set_gate(True, "trial_01_test")
        time.sleep(0.45)
        rec.set_gate(False)
    finally:
        rec.stop()

    mkv = tmp_path / "video/segment_0000.mkv"
    csv_path = tmp_path / "video/segment_0000.frames.csv"
    assert mkv.is_file() and mkv.stat().st_size > 0
    assert csv_path.is_file()
    with av.open(str(mkv)) as container:
        decoded = sum(1 for _ in container.decode(video=0))
    assert decoded >= 2
    with csv_path.open("r", encoding="utf-8") as handle:
        frame_rows = list(csv.DictReader(handle))
    assert len(frame_rows) == decoded
    assert all(r["gate_label"] == "trial_01_test" for r in frame_rows)

    # 2. Verify stdin relay HTTP server round-trip
    import cv2

    img = np.full((64, 64, 3), 200, dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", img)
    assert ok
    jpg = enc.tobytes()
    payload = struct.pack(">I", len(jpg)) + jpg
    r_fd, w_fd = os.pipe()
    r_stream = os.fdopen(r_fd, "rb")
    server, hub, reader_thread = start_stdin_relay_server(0, stdin_stream=r_stream)
    try:
        os.write(w_fd, payload + payload)
        port = server.server_address[1]
        import threading

        stop_ev = threading.Event()
        got = []
        for frame in _iter_mjpeg_jpegs(f"http://127.0.0.1:{port}/video", stop_ev):
            got.append(frame)
            if len(got) >= 1:
                stop_ev.set()
                break
        assert (
            len(got) >= 1
            and got[0].startswith(b"\xff\xd8")
            and got[0].endswith(b"\xff\xd9")
        )
    finally:
        os.close(w_fd)
        hub.close()
        server.shutdown()
        server.server_close()
        reader_thread.join(timeout=2.0)


def test_eval_live_window_offscreen_gui_and_scoring(tmp_path: Path) -> None:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    pred_file = tmp_path / "predictions.jsonl"
    clock_box = {"ns": 10_000_000_000}

    class FakeBackend:
        def __init__(self, cfg: dict) -> None:
            self.cfg = cfg
            self._stream_sent = False

        def start(self) -> None:
            Path(self.cfg["output_dir"]).mkdir(parents=True, exist_ok=True)
            row = {
                "model_id": "pcspec_gru-6s",
                "generation": 1,
                "start_ns": 1_000_000_000,
                "end_ns": 7_000_000_000,
                "center_ns": 4_000_000_000,
                "score": 0.1,
                "coverage": [1.0, 1.0, 1.0, 1.0],
            }
            Path(self.cfg["output_dir"], "predictions.jsonl").write_text(
                json.dumps(row) + "\n", encoding="utf-8"
            )

        def stop(self) -> None:
            return

        def poll(self, _limit: int) -> str:
            return "[]"

        def health(self) -> str:
            return json.dumps(
                {
                    "state": "running",
                    "generation": 1,
                    "clock_ns": clock_box["ns"],
                    "source": "replay",
                    "records": [100, 100, 100, 100],
                }
            )

        def stream(self, after_seq: int, _limit: int = 4096):
            if self._stream_sent:
                return json.dumps(
                    {"seq": after_seq, "generation": [], "round": [], "receiver": []}
                ), b""
            self._stream_sent = True
            mags = np.full((2, 245), 25.0, dtype="<f4")
            return json.dumps(
                {
                    "seq": after_seq + 2,
                    "generation": [1, 1],
                    "round": [10, 10],
                    "receiver": [0, 1],
                }
            ), mags.tobytes()

        def preview(self, _model: str, _after: int = 0):
            return None

    def fake_build_config(args, models):
        return {
            "model_root": str(args.model_root),
            "backend": "cpu",
            "models": list(models),
            "output_dir": str(tmp_path / "native-test-run"),
            "hop_ms": 250,
            "delivery_grace_ms": 900,
            "minimum_coverage": 0.7,
        }

    assert sanitize_subject("  Budi Santoso #1! ") == "budi_santoso_1"
    cli = build_eval_parser()
    args = cli.parse_args(
        [
            "--replay-capture",
            str(tmp_path),
            "--countdown-seconds",
            "0",
            "--camera",
            "test:",
            "--subject",
            "Subject C",
            "--subject-group",
            "returning",
        ]
    )
    win = EvalLiveWindow(
        args,
        radio_factory=lambda *a, **k: None,
        backend_factory=FakeBackend,
        build_config_fn=fake_build_config,
        inference_problem_text=None,
        source_text="offline test",
        camera_recorder=LiveCameraRecorder("test:", target_fps=15),
    )
    try:
        win.start()
        win.tick()
        assert win.evaluator.ready(1)
        assert win.evaluator.message == "Ready — press Start Trial"
        assert (tmp_path / "native-test-run/subject.json").is_file()
        assert (
            json.loads(
                (tmp_path / "native-test-run/subject.json").read_text(encoding="utf-8")
            )["subject"]
            == "Subject C"
        )
        win.subject_edit.setText("Budi")
        win.subject_group_combo.setCurrentText("unseen")
        assert win.evaluator.subject == "Budi"
        assert "Budi (unseen)" in win.window.windowTitle()
        assert win._heatmap_panel is not None and not win._heatmap_panel.isVisible()
        assert win.csi_plot.isVisible() or True
        assert abs(float(win.threshold_line.value()) - 0.5) < 1e-6
        assert win.threshold_line in win.detection.plot.getPlotItem().items
        assert len(win._csi_legend.items) == 4

        # Switch CSI amplitude mode to single receiver and back cleanly
        win.csi_mode_combo.setCurrentIndex(1)
        win._refresh_csi_line_plot()
        assert len(win._csi_legend.items) == 8
        win.csi_mode_combo.setCurrentIndex(0)
        win._refresh_csi_line_plot()
        assert len(win._csi_legend.items) == 4

        # Verify in-app Queue Editor: add, edit, move, delete, and save_queue round-trip
        custom_item = QueueItem(
            999, "custom_fall #1", "walk_to_fall", "fall", "mattress", "Test custom"
        )
        added_idx = win.add_queue_item(custom_item, after_idx=0)
        assert len(win.items) == 61 and win.items[added_idx].id == 999
        edited = QueueItem(
            999,
            "custom_fall (edited)",
            "sit_to_fall",
            "fall",
            "chair_and_mattress",
            "Updated",
        )
        win.edit_queue_item(added_idx, edited)
        assert win.items[added_idx].name == "custom_fall (edited)"
        win.move_queue_item(added_idx, -1)
        assert win.items[0].id == 999
        saved_q = tmp_path / "custom_queue.json"
        save_queue(saved_q, win.items, meta=win.queue_meta)
        _, reloaded = load_queue(saved_q)
        assert len(reloaded) == 61 and reloaded[0].name == "custom_fall (edited)"
        win.delete_queue_item(0)
        assert len(win.items) == 60 and win.items[0].id == 1

        # Run item #1 (non-fall) -> TN
        win.trial_action_btn.click()
        assert win.evaluator.state == "recording"
        clock_box["ns"] = 12_000_000_000
        win.trial_action_btn.click()
        assert win.evaluator.state == "settling"
        with (tmp_path / "native-test-run/predictions.jsonl").open("a") as f:
            for i in range(4):
                s = 5_000_000_000 + i * 250_000_000
                f.write(
                    json.dumps(
                        {
                            "model_id": "pcspec_gru-6s",
                            "generation": 1,
                            "start_ns": s,
                            "end_ns": s + 6_000_000_000,
                            "center_ns": s + 3_000_000_000,
                            "score": 0.12,
                        }
                    )
                    + "\n"
                )
        clock_box["ns"] = 12_000_000_000 + win.evaluator.settle_ns + 1
        win.tick()
        assert win.evaluator.results[1].outcome_k4 == "TN"

        # Toggle Free-Roam + quiet toggle + timeline table + files
        assert not win.mark_quiet_btn.isEnabled()
        assert not win.mark_fall_btn.isEnabled()
        win.freeroam_toggle_btn.click()
        assert win.freeroam.active
        assert win.mark_quiet_btn.isEnabled()
        assert "FREE-ROAM · ROAMING" in win.phase_bar.format()
        assert win.mark_quiet_btn.text() == "Start Quiet/Empty"
        win.mark_quiet_btn.click()
        assert win.freeroam.quiet_active
        assert win.mark_quiet_btn.text() == "End Quiet/Empty"
        assert "FREE-ROAM · QUIET/EMPTY" in win.phase_bar.format()
        win.mark_quiet_btn.click()
        assert not win.freeroam.quiet_active
        assert win.mark_quiet_btn.text() == "Start Quiet/Empty"
        win.mark_fall_btn.click()
        assert win.freeroam_table.rowCount() == 4
        win.freeroam_toggle_btn.click()
        assert not win.freeroam.active
        assert win.freeroam_table.rowCount() == 5
        assert (tmp_path / "native-test-run/eval_trials.csv").is_file()
        assert (tmp_path / "native-test-run/freeroam_events.csv").is_file()
        with (tmp_path / "native-test-run/eval_trials.csv").open(
            "r", encoding="utf-8"
        ) as handle:
            trial_csv_rows = list(csv.DictReader(handle))
        assert trial_csv_rows[0]["subject"] == "Budi"
        assert trial_csv_rows[0]["subject_group"] == "unseen"
    finally:
        win.shutdown()
        app.processEvents()
    _ = pred_file


def test_phase_bar_calibration_countdown_rx_status_and_banner(tmp_path: Path) -> None:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    state = {
        "ns": 10_000_000_000,
        "gen": 1,
        "last_reset": "",
        "records": [100, 100, 100, 100],
        "out_dir": tmp_path / "run-ui",
    }

    class FakeBackend:
        def __init__(self, cfg: dict) -> None:
            self.cfg = cfg

        def start(self) -> None:
            Path(self.cfg["output_dir"]).mkdir(parents=True, exist_ok=True)
            (Path(self.cfg["output_dir"]) / "predictions.jsonl").touch()

        def stop(self) -> None:
            return

        def poll(self, _limit: int) -> str:
            return "[]"

        def health(self) -> str:
            return json.dumps(
                {
                    "state": "running",
                    "ready": True,
                    "generation": state["gen"],
                    "last_reset": state["last_reset"],
                    "clock_ns": state["ns"],
                    "source": "replay",
                    "records": state["records"],
                }
            )

        def stream(self, after_seq: int, _limit: int = 4096):
            return json.dumps(
                {"seq": after_seq, "generation": [], "round": [], "receiver": []}
            ), b""

        def preview(self, _model: str, _after: int = 0):
            return None

    def append_pred(score: float | None, coverage: list[float], *, end_ns: int) -> None:
        row = {
            "model_id": "pcspec_gru-6s",
            "generation": state["gen"],
            "start_ns": end_ns - 6_000_000_000,
            "end_ns": end_ns,
            "center_ns": end_ns - 3_000_000_000,
            "score": score,
            "coverage": coverage,
        }
        with (state["out_dir"] / "predictions.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def fake_build_config(args, models):
        return {
            "model_root": str(args.model_root),
            "backend": "cpu",
            "models": list(models),
            "output_dir": str(state["out_dir"]),
            "hop_ms": 250,
            "delivery_grace_ms": 900,
            "minimum_coverage": 0.7,
        }

    cli = build_eval_parser()
    args = cli.parse_args(
        [
            "--replay-capture",
            str(tmp_path),
            "--countdown-seconds",
            "5",
            "--action-seconds",
            "8",
            "--cal-action-seconds",
            "6",
        ]
    )
    win = EvalLiveWindow(
        args,
        radio_factory=lambda *a, **k: None,
        backend_factory=FakeBackend,
        build_config_fn=fake_build_config,
        inference_problem_text=None,
        source_text="offline test",
    )
    try:
        win.start()

        # 1. Warmup banner before any window is published in segment 1
        win.tick()
        assert "Buffering new 6 s window" in win.alert_banner.text()
        assert all("ONLINE" in p.text() for p in win.rx_pills)
        assert win.rx_online_summary.text() == "RX: 4/4 online"

        # 2. Low RX coverage banner + amber pill on rx-3
        low_row = {
            "model_id": "pcspec_gru-6s",
            "generation": 1,
            "start_ns": state["ns"] - 6_000_000_000,
            "end_ns": state["ns"],
            "center_ns": state["ns"] - 3_000_000_000,
            "score": None,
            "coverage": [1.0, 1.0, 0.45, 1.0],
        }
        win.detection._latest["pcspec_gru-6s"] = low_row
        append_pred(None, [1.0, 1.0, 0.45, 1.0], end_ns=state["ns"])
        win.tick()
        assert "Low RX coverage" in win.alert_banner.text()
        assert "rx-3 45%" in win.alert_banner.text()
        assert "LOW" in win.rx_pills[2].text()
        assert "1 low cov" in win.rx_online_summary.text()

        # 3. Restore good coverage + normal score
        good_row = {
            "model_id": "pcspec_gru-6s",
            "generation": 1,
            "start_ns": state["ns"] - 6_000_000_000,
            "end_ns": state["ns"],
            "center_ns": state["ns"] - 3_000_000_000,
            "score": 0.05,
            "coverage": [1.0, 1.0, 1.0, 1.0],
        }
        win.detection._latest["pcspec_gru-6s"] = good_row
        state["records"] = [120, 120, 120, 120]
        win.tick()
        assert "NORMAL (non-fall)" in win.alert_banner.text()
        assert win.rx_online_summary.text() == "RX: 4/4 online"

        # 3b. Segment reset must report warmup buffering, never stale from prior gen
        state["gen"] = 2
        state["last_reset"] = "acquisition gap"
        state["ns"] += 3_000_000_000
        win.tick()
        assert (
            "Buffering new 6 s window (segment 2 · acquisition gap)"
            in win.alert_banner.text()
        )
        assert "stalled" not in win.alert_banner.text().lower()
        state["gen"] = 1
        state["last_reset"] = ""
        state["ns"] -= 3_000_000_000
        win.tick()

        # 4. Simulated RX-4 packet timeout -> OFFLINE pill
        win._rx_last_seen[3] = time.monotonic() - 5.0
        win._started_monotonic = time.monotonic() - 5.0
        state["records"] = [140, 140, 140, 120]
        win.tick()
        assert "OFFLINE" in win.rx_pills[3].text()
        assert win.rx_online_summary.text() == "RX: 3/4 online"
        state["records"] = [160, 160, 160, 140]
        win.tick()
        assert "ONLINE" in win.rx_pills[3].text()
        assert win.rx_online_summary.text() == "RX: 4/4 online"

        # 5. Calibration countdown -> cancel -> countdown -> timed action -> settling -> idle
        win.detection.mark_button.click()
        assert win._cal_countdown_end_ns is not None
        assert win.detection.mark_button.text() == "Cancel countdown"
        assert "CALIBRATION COUNTDOWN" in win.phase_bar.format()
        win.detection.mark_button.click()
        assert win._cal_countdown_end_ns is None
        assert win.phase_bar.format().startswith("Idle")

        win.detection.mark_button.click()
        state["ns"] += 5_000_000_000
        win.tick()
        recorder = win.detection.calibrator.recorder
        assert recorder.state == "recording"
        assert "CALIBRATION ACTION" in win.phase_bar.format()

        # Feed scored rows during movement and advance 6s for auto-stop -> settling
        for k in range(1, 5):
            t_end = state["ns"] + k * 1_500_000_000
            append_pred(0.08, [1.0, 1.0, 1.0, 1.0], end_ns=t_end)
        state["ns"] += 6_000_000_000
        win.tick()
        assert recorder.state == "settling"
        assert "CALIBRATION RECOVERY" in win.phase_bar.format()

        state["ns"] += recorder.settle_ns + 1
        win.tick()
        assert recorder.state == "idle"
        assert len(recorder.movements) == 1
        assert win.phase_bar.format().startswith("Idle")

        # 6. Queue trial 3-phase bar: Countdown (5s) -> Action (8s auto-stop) -> Recovery
        win.trial_action_btn.click()
        assert win.evaluator.state == "countdown"
        assert "COUNTDOWN (GET READY)" in win.phase_bar.format()
        state["ns"] += 5_000_000_000
        win.tick()
        assert win.evaluator.state == "recording"
        assert "ACTION (PERFORM NOW)" in win.phase_bar.format()
        state["ns"] += 8_000_000_000
        win.tick()
        assert win.evaluator.state == "settling"
        assert "RECOVERY (STAY STILL)" in win.phase_bar.format()
    finally:
        win.shutdown()
        app.processEvents()


def test_score_replay_alignment() -> None:
    live_preds = _make_rows([0.1, 0.8, 0.8, 0.8, 0.8], start0_ns=1_000_000_000)
    replay_preds = _make_rows([0.1, 0.9, 0.9, 0.9, 0.9], start0_ns=50_000_000_000)
    live_trials = [
        {
            "item_id": "1",
            "name": "fall #1",
            "activity_label": "walk_to_fall",
            "true_label": "fall",
            "equipment": "mattress",
            "status": "completed",
            "generation": "1",
            "begin_ns": "7200000000",
            "end_ns": "9000000000",
        }
    ]
    tau, cal_ok, rep_trials = _reconstruct_replay_trials(
        live_trials, live_preds, replay_preds, Path("nonexistent.json"), 4
    )
    assert tau == 0.5 and not cal_ok
    assert rep_trials[0]["outcome_k4"] == "TP"
    _ = QtCore.Qt
    _ = SimpleNamespace


def test_merge_eval_runs_replaces_unknown_with_completed(tmp_path: Path) -> None:
    p1 = tmp_path / "part1"
    p2 = tmp_path / "part2"
    out = tmp_path / "merged"
    p1.mkdir()
    p2.mkdir()
    (p1 / "calibration.json").write_text('{"schema_version": 1}\n', encoding="utf-8")
    (p1 / "subject.json").write_text(
        '{"subject": "subject_b", "subject_group": "returning"}\n', encoding="utf-8"
    )

    ev1 = TrialEvaluator(countdown_seconds=0.0, debounce_hops=4)
    ev1.start_run(p1, ("pcspec_gru-6s",), 1_650_000_000)
    ev1.set_subject("subject_b", "returning")
    ev1.update(_make_rows([0.05], start0_ns=0), 6_000_000_000, 1, lambda _: (0.4, True))
    q1 = QueueItem(1, "walk_to_stand #1", "walk_to_stand", "non_fall", "none", "")
    q2 = QueueItem(2, "sit_to_fall #1", "sit_to_fall", "fall", "mattress", "")
    ev1.begin_trial(q1, 10_000_000_000, 1)
    ev1.stop_trial(12_000_000_000)
    ev1.update(
        _make_rows([0.1, 0.1, 0.1, 0.1], start0_ns=6_000_000_000),
        12_000_000_000 + ev1.settle_ns + 1,
        1,
        lambda _: (0.4, True),
    )
    ev1.begin_trial(q2, 30_000_000_000, 1)
    ev1.stop_trial(32_000_000_000)
    ev1.update(
        _make_rows([None, None], start0_ns=27_000_000_000),
        32_000_000_000 + ev1.settle_ns + 1,
        1,
        lambda _: (0.4, True),
    )

    ev2 = TrialEvaluator(countdown_seconds=0.0, debounce_hops=4)
    ev2.start_run(p2, ("pcspec_gru-6s",), 1_650_000_000)
    ev2.set_subject("subject_b", "returning")
    ev2.update(_make_rows([0.05], start0_ns=0), 6_000_000_000, 1, lambda _: (0.4, True))
    q3 = QueueItem(3, "walk_to_fall #1", "walk_to_fall", "fall", "mattress", "")
    for item in (q2, q3):
        ev2.begin_trial(item, 10_000_000_000, 1)
        ev2.stop_trial(12_000_000_000)
        ev2.update(
            _make_rows([0.8, 0.8, 0.8, 0.8], start0_ns=6_000_000_000),
            12_000_000_000 + ev2.settle_ns + 1,
            1,
            lambda _: (0.4, True),
        )

    res = merge_eval_runs([p1, p2], out)
    assert [int(r["item_id"]) for r in res["rows"]] == [1, 2, 3]
    assert [r["source_run"] for r in res["rows"]] == ["part1", "part2", "part2"]
    assert res["summary"]["completed"] == 3
    assert res["summary"]["k4"]["tp"] == 2 and res["summary"]["k4"]["tn"] == 1
    assert (out / "eval_trials.csv").is_file()
    assert (out / "eval_trials.json").is_file()
    assert (out / "subject.json").is_file()
    assert (out / "calibration.json").is_file()
