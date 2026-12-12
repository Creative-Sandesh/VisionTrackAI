<div align="center">

# ◈ VisionTrack AI

### Intelligent Human Tracking & Behavior Analytics

*Turning CCTV footage into structured, interpretable movement insights.*

![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)
![YOLO11](https://img.shields.io/badge/YOLO11-Pose-6D28D9?style=for-the-badge)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer_Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)

![Tests](https://img.shields.io/badge/Tests-51_passed-22C55E?style=flat-square)
![Coverage](https://img.shields.io/badge/Coverage-84%25-22C55E?style=flat-square)
![Ruff](https://img.shields.io/badge/Ruff-passed-22C55E?style=flat-square)
![Status](https://img.shields.io/badge/Status-Phase_11_verified_baseline-F59E0B?style=flat-square)

[Overview](#overview) · [Features](#features) · [Architecture](#architecture) · [Quick start](#installation) · [Benchmarks](#performance-evaluation) · [Demo](#demonstration)

</div>

---

## Overview

VisionTrack AI transforms recorded CCTV footage into annotated video and structured human movement analytics. It combines YOLO11 pose estimation, BoT-SORT multi-person tracking, polygon-based spatial analysis and interpretable behavior recognition in a configurable Python pipeline.

Developed by **Sandesh Bohara** as an AI/ML Developer internship technical assignment.

## At a glance

<div align="center">

| **32.54 FPS** | **51 tests** | **84% coverage** | **3 zones** |
| :---: | :---: | :---: | :---: |
| Exploratory throughput | Passed | Source coverage | Configured polygons |

</div>

> [!NOTE]
> These are reported Phase 11 results. The FPS figure comes from a short 12-frame, single-run experiment; it is not a sustained performance guarantee.

## Features

| Capability | What it delivers |
| :--- | :--- |
| **01 · Perception** | Person detection and 17-point pose estimation |
| **02 · Tracking** | Persistent track IDs and motion histories |
| **03 · Spatial intelligence** | Polygon membership, zone transitions and cumulative dwell |
| **04 · Behavior analytics** | Interpretable pose and motion heuristics |
| **05 · Observability** | Live overlays, stage profiling and rotating logs |
| **06 · Data export** | Annotated MP4, JSON, JSONL and CSV |

<details>
<summary><b>View complete feature list</b></summary>

- Person detection, bounding boxes, pose keypoints and persistent tracking IDs.
- Three configurable polygon zones with entry and exit events and cumulative dwell time.
- Rule-based walking, standing, sitting, reaching and hand-raising recognition with temporal smoothing.
- Per-person trajectory trails and extended-dwell alerts.
- Live FPS, tracking counts, zone occupancy and annotated MP4 export.
- Structured JSON, JSONL and CSV events and session summaries.
- YAML configuration, CLI overrides and headless execution.
- Rotating application logs, graceful shutdown, resource cleanup and stage-level profiling.
- Repeatable model benchmarks and automated tests.

</details>

---

## Architecture

```mermaid
flowchart TD
    A[CCTV video] --> B[OpenCV frame processing]
    B --> C[YOLO11 pose estimation]
    C --> D[BoT-SORT tracking]
    D --> E[Zone and dwell analytics]
    D --> F[Behavior recognition]
    D --> G[Trajectory tracking]
    E --> H[Event processing]
    F --> H
    G --> H
    E --> I[Visualization]
    F --> I
    G --> I
    H --> J[JSON / JSONL / CSV]
    I --> K[Live display / MP4]
    L[YAML configuration and CLI] -.-> B
    L -.-> D
    L -.-> H
    classDef input fill:#164e63,stroke:#67e8f9,color:#fff
    classDef engine fill:#4338ca,stroke:#a5b4fc,color:#fff
    classDef analytics fill:#115e59,stroke:#5eead4,color:#fff
    classDef output fill:#334155,stroke:#94a3b8,color:#fff
    class A,B input
    class C,D engine
    class E,F,G analytics
    class H,I,J,K,L output
```

## Technology stack

| Component | Technology |
|---|---|
| Language | Python 3.13 |
| Computer vision | OpenCV, NumPy |
| Detection and pose | Ultralytics YOLO11 Pose |
| Tracking | BoT-SORT |
| Acceleration | PyTorch, CUDA |
| Configuration | YAML, PyYAML, argparse |
| Testing and quality | pytest, pytest-cov, Ruff |
| Environment management | uv |

## Project structure

<details>
<summary><b>Explore repository layout</b></summary>

```text
visiontrack-ai/
├── main.py                 # CLI entry point
├── benchmark.py            # Repeatable model benchmarks
├── configs/
│   ├── app.yaml            # Application configuration
│   └── botsort.yaml        # Tracker configuration
├── src/
│   ├── pipeline.py         # Processing orchestration
│   ├── config.py           # Configuration validation
│   ├── detection.py        # YOLO inference and tracking
│   ├── pose.py             # Keypoint visualization
│   ├── actions.py          # Pose-based action rules
│   ├── motion.py           # Temporal motion analysis
│   ├── behavior.py         # Behavior classification
│   ├── zones.py            # Polygon geometry
│   ├── dwell.py            # Zone visits and dwell time
│   ├── trajectory.py       # Movement histories
│   ├── event_logger.py     # Structured event export
│   ├── event_state.py      # Event deduplication
│   ├── video_writer.py     # Annotated video export
│   ├── visualization.py    # On-frame annotations
│   ├── metrics.py          # Processing metrics
│   ├── profiler.py         # Stage-level profiling
│   ├── logger.py           # Application logging
│   ├── resources.py        # Resource cleanup
│   ├── shutdown.py         # Graceful termination
│   └── utils.py            # Timestamp utilities
├── tests/                  # Unit and integration tests
├── data/                   # Local authorized footage
├── outputs/                # Generated sessions and benchmarks
├── logs/                   # Application logs
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── requirements-lock.txt
└── README.md
```

</details>

---

## Installation

### Prerequisites

- Python 3.13 and uv.
- A supported NVIDIA GPU and compatible driver for CUDA acceleration (recommended).
- Local YOLO11 pose model weights and authorized video footage.

Clone the repository using its GitHub URL, then open the project directory. Install dependencies:

```powershell
uv sync
```

The development environment uses CUDA-enabled PyTorch on Windows. Ensure the PyTorch build matches your hardware and driver; the environment snapshot may require the matching PyTorch wheel index. Do not replace a working CUDA installation unnecessarily.

Check GPU availability:

```powershell
uv run python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

Place `yolo11n-pose.pt` in the project root (or configure its local path). Place authorized footage at `data/CCTV_FOOTAGE.mp4` or specify a different input. Obtain model weights from the official [Ultralytics YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/).

## Usage

```powershell
# Normal execution
uv run python main.py

# Headless processing
uv run python main.py --headless

# Custom input
uv run python main.py --video data/CCTV_FOOTAGE.mp4

# Alternative inference resolution
uv run python main.py --imgsz 640

# Disable annotated video export
uv run python main.py --headless --no-save

# Inspect supported arguments
uv run python main.py --help
```

### Keyboard controls

| Key | Action |
|---|---|
| Q | Stop processing gracefully |
| T | Toggle trajectory trails |
| M | Toggle movement information |
| K | Toggle knee-angle visualization |
| Ctrl+C | Request termination |

## Configuration

Edit `configs/app.yaml` to configure the input, model, confidence threshold, inference size, zones, dwell threshold, visualization, logging and profiling. Tracker settings are stored in `configs/botsort.yaml`.

Illustrative excerpt from the development configuration:

```yaml
video:
  source: data/CCTV_FOOTAGE.mp4
  width: 1280
  height: 720
model:
  path: yolo11n-pose.pt
  confidence: 0.35
  image_size: 960
  iou: 0.7
dwell:
  missing_timeout: 1.0
  loitering_threshold: 15.0
zones:
  - name: Zone A
    points: [[846, 124], [965, 104], [1179, 468], [978, 511]]
    color: [0, 255, 0]
```

This is an excerpt, not a replacement for the full configuration. Polygon coordinates refer to the resized frame; redefine them when changing camera perspective or frame dimensions. OpenCV colors use BGR order. Command-line overrides take precedence over YAML settings.

## How it works

### Detection and tracking

YOLO11 Pose provides person bounding boxes and 17 COCO human keypoints in one inference pass. Confidence filtering and non-maximum suppression help reduce low-confidence and redundant detections. BoT-SORT associates detections across frames using motion prediction and matching; appearance-based matching depends on tracker configuration. Brief occlusions can be tolerated, but identity continuity is not guaranteed.

### Spatial and dwell analytics

The bottom-center of each bounding box approximates the person's floor position. OpenCV polygon membership tests determine whether that point lies within each configured zone. Visits are tracked independently by tracking ID and zone.

Cumulative dwell is the sum of completed visit durations plus the elapsed duration of any active visit. Video-relative timestamps prevent processing speed from distorting dwell measurements. Frame-index timing assumes a reliable constant source frame rate. Missing tracks are handled using a timeout; inferred exits are not equivalent to observed exits.

### Behavior recognition

The behavior engine combines pose geometry, joint angles and normalized image-space motion. Wrist position relative to the shoulder supports hand-raising detection; elbow extension supports reaching; hip and knee angles provide posture cues. Temporal smoothing reduces rapid label changes. Missing or unreliable keypoints limit classification confidence.

These are interpretable heuristics, not a trained action-recognition model. Extended dwell describes time spent in a zone, not suspicious intent.

### Trajectories and events

Bounded per-ID center-point histories visualize movement. Minimum displacement filtering reduces jitter, and long observation gaps interrupt trails. Distances are measured in pixels, not calibrated physical units. State transitions generate structured events rather than logging every unchanged observation. Exported dwell event buffers are drained while cumulative counts are retained.

## Generated outputs

Each processing session creates a directory under the configured output location:

```text
outputs/<session_id>/
├── annotated_video.mp4
├── events.json
├── events.jsonl
├── events.csv
└── summary.json
```

Video export is optional. Session summaries include processing metrics, profiling and completion status.

Example event (illustrative, not an actual measured observation):

```json
{
  "timestamp": "00:01:14.50",
  "event": "behavior_change",
  "track_id": 12,
  "zone": "Zone A",
  "action": "Reaching",
  "dwell_time_sec": 18.4
}
```

Additional event fields may include numeric timestamps, previous action, confidence, center coordinates, pixel distance and reason. Fields not applicable to a particular event may be null.

## Performance evaluation

Development hardware: NVIDIA RTX 4060 Laptop GPU (8 GB VRAM), Intel Core i7 14th generation, 16 GB RAM, Windows, CUDA-enabled PyTorch.

The Phase 11 engineering report recorded the following exploratory results using the same CCTV video, headless mode, 12 frames, 2 warmup frames and one run per available model.

| Model / inference size | Inference + tracking (ms/frame) | End-to-end FPS after warmup | Peak PyTorch allocation (MB) | Execution (s) |
|---|---:|---:|---:|---:|
| YOLO11n-pose / 640 | 20.89 | 29.06 | 48.47 | 4.4443 |
| YOLO11n-pose / 960 | 19.67 | 32.54 | 60.95 | 4.6993 |
| YOLO11s-pose / 640 | — | — | — | — |
| YOLO11m-pose / 640 | 21.07 | 29.54 | 102.65 | 3.9170 |

YOLO11s weights were unavailable. These short, single-run measurements are not sufficient to establish reliable model rankings or accuracy claims. Peak PyTorch allocation is not total GPU VRAM usage. YOLO11n-pose at 960 remains a provisional configuration pending longer benchmarks and visual quality evaluation.

Run a longer comparison:

```powershell
uv run python benchmark.py --frames 300 --warmup 30 --runs 3
```

The benchmark runner exports JSON and CSV results. Evaluate detection quality, tracking continuity and pose quality alongside throughput.

## Testing

```powershell
uv run python -m pytest tests/ -v
uv run python -m pytest tests/ --cov=src --cov-report=term-missing
uv run python -m ruff check src main.py tests benchmark.py
uv run python -m ruff format --check src main.py tests benchmark.py
```

Reported Phase 11 verification (13 December 2026):

- 51 automated tests passed.
- 84% source-code coverage (1168 statements, 185 missed).
- Syntax compilation, Ruff lint and formatting checks passed.
- Real GPU smoke test processed three frames and reopened three annotated MP4 frames successfully.

Full-footage validation, longer repeated benchmarks, GUI verification and labeled quality evaluation remain outstanding. These results describe the reported Phase 11 baseline, not a new independent test run.

---

## Known limitations

- Occlusion, crowding and similar appearances may cause missed detections or ID switches.
- Low lighting, distant people and unusual camera angles can reduce detection and pose quality.
- Rule-based behavior labels may confuse similar actions, such as sitting and crouching.
- Tracking IDs represent temporary tracks, not verified personal identities.
- Pixel distances are not physical distances without camera calibration.
- Zone membership depends on the accuracy of the estimated floor point and configured polygons.
- Variable-frame-rate footage and inaccurate container metadata can affect timing or decode diagnostics.
- Long-running multi-camera operation has not been validated.
- No labeled detection, tracking or behavior accuracy metrics are claimed.

## Future improvements

- Longer repeated benchmarks and manually labeled evaluation footage.
- Improved occlusion recovery and tracker tuning.
- Camera calibration and perspective-aware motion estimation.
- Domain-specific low-light evaluation and model fine-tuning.
- Learned temporal action recognition for more complex behaviors.
- Independent camera workers, GPU batching, asynchronous event queues and persistent analytics storage for multi-camera scaling.

## Privacy and responsible use

Use only footage you are authorized to process. Keep private CCTV footage, generated videos, model weights, logs and sensitive analytics out of the public repository. Behavior labels and extended-dwell alerts should be treated as uncertain observations, not evidence of intent or wrongdoing.

## Demonstration

A representative 30–60 second annotated clip should show detection, persistent IDs, zone transitions, dwell, behavior labels, trajectories and FPS. The final demo link will be added after the clip is generated, reviewed and authorized for sharing.

## Author

<div align="center">

### Sandesh Bohara

**AI/ML & Software Development Enthusiast**

Built as a computer vision and behavior analytics internship technical assignment.

---

*VisionTrack AI · From pixels to actionable analytics*

[Back to top](#-visiontrack-ai)

</div>
