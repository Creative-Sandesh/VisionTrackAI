import argparse
import logging
import sys

from src.config import AppConfig
from src.pipeline import run_pipeline


def parse_args():

    # Initialize command-line parser
    parser = argparse.ArgumentParser(
        description="VisionTrack AI - Human Behavior Analytics"
    )

    parser.add_argument(
        "--config", default="configs/app.yaml", help="Application configuration file"
    )

    parser.add_argument("--video", help="Input video path")

    parser.add_argument("--model", help="YOLO pose model path")

    parser.add_argument(
        "--confidence", type=float, help="Person detection confidence threshold"
    )

    parser.add_argument("--imgsz", type=int, help="Model inference image size")

    parser.add_argument("--output", help="Output directory")

    parser.add_argument(
        "--headless", action="store_true", help="Disable graphical display"
    )

    parser.add_argument(
        "--no-save", action="store_true", help="Disable annotated video saving"
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        help="Stop after this many frames (useful for benchmarks)",
    )
    parser.add_argument(
        "--warmup-frames",
        type=int,
        help="Frames excluded from average latency measurements",
    )

    return parser.parse_args()


def main():

    # Parse command-line arguments
    args = parse_args()

    # Load application configuration
    config = AppConfig(args.config)

    # Apply command-line overrides
    if args.video is not None:
        config.set("video", "source", args.video)

    if args.model is not None:
        config.set("model", "path", args.model)

    if args.confidence is not None:
        config.set("model", "confidence", args.confidence)

    if args.imgsz is not None:
        config.set("model", "image_size", args.imgsz)

    if args.output is not None:
        config.set("output", "directory", args.output)

    if args.headless:
        config.set("video", "display", False)

    if args.no_save:
        config.set("video", "save_video", False)

    if args.max_frames is not None:
        config.set("video", "max_frames", args.max_frames)

    if args.warmup_frames is not None:
        config.set("profiling", "warmup_frames", args.warmup_frames)

    # Validate updated configuration
    config.validate()

    # Start processing pipeline
    return run_pipeline(config)


if __name__ == "__main__":
    try:
        status = main()
        if status == "interrupted":
            sys.exit(130)
        if status == "error":
            sys.exit(1)

    except KeyboardInterrupt:
        print("\nVisionTrack AI interrupted")
        sys.exit(130)

    except Exception:
        logging.getLogger("visiontrack").exception("VisionTrack AI failed")
        sys.exit(1)
