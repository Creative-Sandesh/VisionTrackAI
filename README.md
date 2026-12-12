# Vision Track

Detects people in `data/CCTV_FOOTAGE.mp4` with the included YOLO model and
displays bounding boxes, people count, FPS, and latency.

From the project directory, install dependencies and run the application:

```powershell
uv sync
uv run python main.py
```

Press `q` to close the video window. Run `uv run python check_environment.py`
to inspect CPU and GPU support.
