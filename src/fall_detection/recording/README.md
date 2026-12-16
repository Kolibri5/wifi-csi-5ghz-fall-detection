# Recording and review

Run `uv run --no-sync csi-sessions` to open the session library. Choose **New
session** and enter the participant. **Guided protocol** uses the selected
scenario blocks and their timings. Choose **Open recording console** when the
trial count is correct. **Continuous non-fall recording** shows the planned
duration from the segment length and maximum count. It starts automatically
when the inputs are ready. Optional video defaults to 1280 × 720 at 30 fps.

The console shows the current cue, signals, input status, queue and camera
preview together. Drag the dividers to resize the panels. The monitoring area
scrolls in smaller windows. **Radio details** opens the receiver plots and
diagnostics.
In guided mode, confirm the action after the performer moves, then accept,
retry or skip. An attempt with coverage warnings needs a second Accept press.
A radio interruption invalidates the active attempt and blocks starts until
the inputs recover.

| Shortcut | Console action |
| --- | --- |
| Space, Page Down, Right | Start, confirm or accept according to the current phase |
| R, Page Up, Left | Retry |
| S | Skip |
| Escape | Abort the active attempt |
| E | Edit the unlocked queue |
| N | Attach a note |
| Ctrl+W | Close and pause, with the option to seal a completed session |

**Performer screen** uses the second display when available. In the library,
filter by lifecycle status or search by participant, date or session.
**Resume** uses a paused folder and **Review** opens a paused folder or sealed
archive. **More actions** contains **Seal**, **Convert legacy** and
**Discard empty** where available. Sealing verifies the archive and moves the
working folder aside. Discarding moves a session without attempts to
recoverable trash.

Review orders attempts by recording order and filters them in memory. J/K moves
through visible attempts. Click a signal or drag the timeline cursor to seek
video. Switch the detail plot between CSI amplitude and RSSI while keeping the
current time. O and Shift+O mark onset and end, and I/X set inclusion. The
annotation panel shows autosave status and conflicts. Reviews save to
`data/annotations/<id>/review.json`. The Session tab contains metadata, plan
history, events and receiver coverage.

For an offline run with the same app and a test camera, use:

```sh
uv run --no-sync csi-sessions --simulate --sessions-dir /tmp/csi-demo/sessions \
  --new --participant demo --camera test:
```

`runner.py` starts and closes inputs, `engine.py` owns deadlines and is the only
writer while recording, `views.py` builds the presentation state, and `reader.py`
replays recorded sessions. The [dataset format](../../../docs/dataset-format.md)
describes archives and reviews. The [video guide](../../../docs/video-recording.md)
describes capture settings and timing.
