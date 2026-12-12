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
`--model`, `--confidence`, `--imgsz`, `--output`, `--max-frames`, and
`--warmup-frames`. Relative paths in the
configuration and CLI are resolved from the project directory.

Each run creates a session folder under `outputs/` by default with `events.csv`,
`events.jsonl`, `events.json`, and `summary.json`. When saving is enabled, it
also contains `annotated_video.mp4`. Application logs go to `logs/`.
The summary includes source FPS, processing FPS, end-to-end FPS after warmup,
stage latencies, and GPU memory allocated by PyTorch. GPU inference timing
synchronizes CUDA when `profiling.synchronize_cuda` is enabled.

In the display window, press `q` to stop, `t` to toggle trajectories, `m` to
toggle movement details, or `k` to toggle knee angles. Ctrl+C also closes the
pipeline and writes an `interrupted` session summary.

Run `uv run python check_environment.py` to inspect CPU and GPU support.

## Tests and code checks

```powershell
uv run python -m pytest tests/ -v
uv run python -m pytest tests/ --cov=src --cov-report=term-missing
uv run python -m ruff check src main.py tests benchmark.py
uv run python -m ruff format --check src main.py tests benchmark.py
```

## Benchmark

```powershell
uv run python benchmark.py --frames 120 --warmup 10 --runs 3
```

The benchmark uses the same footage, confidence, tracker, and headless settings
for YOLO11n-pose at 640 and 960, YOLO11s-pose at 640, and YOLO11m-pose at
640. Missing local weights are marked `missing_weights`; no model is downloaded.
Results are written to `outputs/benchmarks/<session>/benchmark.json` and
`benchmark.csv`. Use a larger frame count for stable measurements. Compare
models on the same machine without other GPU workloads.

For quality review, inspect the saved annotated video or a consistent set of
frames from each model. Record missed and false person detections, track ID
switches after occlusion, unstable tracks, and visibly misplaced pose joints.
The timing benchmark does not measure accuracy.

The lock file records this Windows Python 3.13 CUDA environment. Recreating the
CUDA PyTorch wheels may require the matching PyTorch package index. The default
`uv sync` uses the unpinned runtime dependencies in `pyproject.toml`.
