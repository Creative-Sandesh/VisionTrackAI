# Vision Track

Vision Track processes CCTV video with YOLO pose detection and BoT-SORT tracking.
It draws people, poses, trajectories, and configured zones, then records behavior,
zone entry and exit, and dwell events.

## Run

From the project directory:

```powershell
uv sync
uv run python main.py
```

Place `yolo11n-pose.pt` in the project directory and the input video at
`data/CCTV_FOOTAGE.mp4`, or supply their paths with `--model` and `--video`.

The defaults are in `configs/app.yaml`. Use a different video or run without a
display window:

```powershell
uv run python main.py --video data/CCTV_FOOTAGE.mp4 --headless
```

Use `--no-save` to skip the annotated video. Other overrides are `--config`,
`--model`, `--confidence`, `--imgsz`, and `--output`. Relative paths in the
configuration and CLI are resolved from the project directory.

Each run creates a session folder under `outputs/` by default with `events.csv`,
`events.jsonl`, `events.json`, and `summary.json`. When saving is enabled, it
also contains `annotated_video.mp4`. Application logs go to `logs/`.

In the display window, press `q` to stop, `t` to toggle trajectories, `m` to
toggle movement details, or `k` to toggle knee angles. Ctrl+C also closes the
pipeline and writes an `interrupted` session summary.

Run `uv run python check_environment.py` to inspect CPU and GPU support.
