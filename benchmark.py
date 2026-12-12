"""Run repeatable, headless model comparisons on the same video."""

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime

from src.config import PROJECT_ROOT, AppConfig

EXPERIMENTS = {
    "n640": ("yolo11n-pose.pt", 640),
    "n960": ("yolo11n-pose.pt", 960),
    "s640": ("yolo11s-pose.pt", 640),
    "m640": ("yolo11m-pose.pt", 640),
}


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark VisionTrack pose models")
    parser.add_argument("--config", default="configs/app.yaml")
    parser.add_argument("--video", help="Same source video for all experiments")
    parser.add_argument("--output", default="outputs/benchmarks")
    parser.add_argument("--frames", type=int)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--runs", type=int)
    parser.add_argument(
        "--models", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS)
    )
    parser.add_argument("--timeout-sec", type=int, default=1800)
    return parser.parse_args()


def main():
    args = parse_args()
    config = AppConfig(args.config)
    video = config.resolve_path(args.video) if args.video else config.video_path
    if not video.is_file():
        raise FileNotFoundError(f"Benchmark video not found: {video}")
    frames = (
        args.frames
        if args.frames is not None
        else config.get("benchmarking", "frames", 120)
    )
    warmup = (
        args.warmup
        if args.warmup is not None
        else config.get("benchmarking", "warmup_frames", 10)
    )
    runs = args.runs if args.runs is not None else config.get("benchmarking", "runs", 3)
    if frames < 1 or runs < 1 or warmup < 0 or warmup >= frames:
        raise ValueError("Require frames > warmup >= 0 and runs >= 1")

    base = config.resolve_path(args.output)
    session = base / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    session.mkdir(parents=True, exist_ok=False)
    records = []
    for key in args.models:
        model_name, image_size = EXPERIMENTS[key]
        model_path = PROJECT_ROOT / model_name
        for run in range(1, runs + 1):
            record = {
                "experiment": key,
                "model": model_name,
                "image_size": image_size,
                "run": run,
                "video": str(video),
                "requested_frames": frames,
                "warmup_frames": warmup,
                "status": "missing_weights" if not model_path.is_file() else "failed",
                "processed_frames": None,
                "inference_latency_ms": None,
                "end_to_end_fps": None,
                "gpu_peak_mb": None,
                "processing_duration_sec": None,
                "summary_path": None,
                "error": None,
            }
            if model_path.is_file():
                run_output = session / f"{key}-run{run}"
                command = [
                    sys.executable,
                    str(PROJECT_ROOT / "main.py"),
                    "--config",
                    str(config.config_path),
                    "--video",
                    str(video),
                    "--model",
                    str(model_path),
                    "--imgsz",
                    str(image_size),
                    "--output",
                    str(run_output),
                    "--headless",
                    "--no-save",
                    "--max-frames",
                    str(frames),
                    "--warmup-frames",
                    str(warmup),
                ]
                try:
                    process = subprocess.run(
                        command,
                        cwd=PROJECT_ROOT,
                        capture_output=True,
                        text=True,
                        timeout=args.timeout_sec,
                        check=False,
                    )
                    if process.returncode:
                        record["error"] = (
                            process.stderr[-1000:] or process.stdout[-1000:]
                        )
                    else:
                        summary_path = next(run_output.glob("*/summary.json"))
                        summary = json.loads(summary_path.read_text(encoding="utf-8"))
                        profile = summary["profiling"]
                        record.update(
                            status=summary["status"],
                            processed_frames=summary["processed_frames"],
                            inference_latency_ms=profile["stage_latency_ms"][
                                "inference_tracking"
                            ],
                            end_to_end_fps=profile["end_to_end_fps"],
                            gpu_peak_mb=profile["gpu_memory"]["peak_allocated_mb"],
                            processing_duration_sec=profile["total_execution_sec"],
                            summary_path=str(summary_path),
                        )
                except (
                    OSError,
                    StopIteration,
                    ValueError,
                    subprocess.TimeoutExpired,
                ) as exc:
                    record["error"] = str(exc)
            records.append(record)
            print(f"{key} run {run}: {record['status']}")

    payload = {
        "video": str(video),
        "frames": frames,
        "warmup_frames": warmup,
        "runs": runs,
        "results": records,
    }
    (session / "benchmark.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    with (session / "benchmark.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"Benchmark results: {session}")
    return 0 if any(record["status"] == "completed" for record in records) else 2


if __name__ == "__main__":
    raise SystemExit(main())
