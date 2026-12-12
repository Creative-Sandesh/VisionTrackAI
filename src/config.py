import math
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class AppConfig:
    def __init__(self, config_path="configs/app.yaml"):

        # Resolve configuration path
        self.config_path = self.resolve_path(config_path)

        # Validate configuration file
        if not self.config_path.is_file():
            raise FileNotFoundError(f"Configuration not found: {self.config_path}")

        # Load YAML configuration
        try:
            with self.config_path.open(encoding="utf-8") as file:
                self.data = yaml.safe_load(file)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML in {self.config_path}: {exc}") from exc

        self.validate()

    @staticmethod
    def resolve_path(path):

        # Resolve paths relative to project root
        if not isinstance(path, (str, Path)) or not str(path).strip():
            raise ValueError("Path must be a non-empty string")
        path = Path(path)

        if not path.is_absolute():
            path = PROJECT_ROOT / path

        return path.resolve()

    def get(self, section, key, default=None):

        # Retrieve configuration value
        return self.data.get(section, {}).get(key, default)

    def set(self, section, key, value):

        # Override configuration value
        self.data.setdefault(section, {})[key] = value

    @property
    def frame_size(self):

        return (self.get("video", "width"), self.get("video", "height"))

    @property
    def video_path(self):

        return self.resolve_path(self.get("video", "source"))

    @property
    def output_dir(self):

        return self.resolve_path(self.get("output", "directory"))

    @property
    def zones(self):

        return self.data["zones"]

    def validate(self):

        # Validate configuration structure
        if not isinstance(self.data, dict):
            raise TypeError("Invalid YAML configuration")

        required_sections = [
            "application",
            "video",
            "model",
            "tracking",
            "behavior",
            "dwell",
            "trajectory",
            "visualization",
            "output",
            "zones",
        ]

        for section in required_sections:
            if section not in self.data:
                raise ValueError(f"Missing configuration section: {section}")

            if section != "zones" and not isinstance(self.data[section], dict):
                raise TypeError(f"Invalid section: {section}")

        for section in (
            "logging",
            "profiling",
            "benchmarking",
            "resources",
            "performance",
        ):
            if section in self.data and not isinstance(self.data[section], dict):
                raise ValueError(f"Invalid section: {section}")

        def number(section, key, minimum=0, maximum=None, default=None):
            value = self.get(section, key, default)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value < minimum
                or (maximum is not None and value > maximum)
            ):
                raise ValueError(f"Invalid {section}.{key}: {value!r}")
            return value

        def integer(section, key, minimum=0, default=None):
            value = self.get(section, key, default)
            if type(value) is not int or value < minimum:
                raise ValueError(f"Invalid {section}.{key}: {value!r}")
            return value

        def boolean(section, key, default=None):
            value = self.get(section, key, default)
            if type(value) is not bool:
                raise ValueError(f"Invalid {section}.{key}: {value!r}")

        for section, key in (
            ("video", "source"),
            ("model", "path"),
            ("output", "directory"),
        ):
            self.resolve_path(self.get(section, key))

        for key in ("save_video", "display"):
            boolean("video", key)
        for key in ("show_trajectory", "show_movement_info", "show_knee_angle"):
            boolean("visualization", key)
        boolean("profiling", "enabled", True)
        boolean("profiling", "synchronize_cuda", True)
        boolean("resources", "fail_on_cleanup_error", True)

        max_frames = self.get("video", "max_frames")
        if max_frames is not None:
            integer("video", "max_frames", 1)

        number("tracking", "timeout", 0.001)
        number("behavior", "smoothing_seconds", 0)
        number("behavior", "walking_threshold", 0)
        number("dwell", "missing_timeout", 0)
        number("dwell", "loitering_threshold", 0.001)
        number("trajectory", "min_distance", 0)
        number("trajectory", "max_gap", 0.001)
        number("performance", "warning_latency_ms", 0.001, default=200.0)
        number("performance", "warning_gpu_memory_mb", 0.001, default=7168.0)
        integer("profiling", "warmup_frames", 0, default=10)
        integer("benchmarking", "frames", 1, default=120)
        integer("benchmarking", "warmup_frames", 0, default=10)
        integer("benchmarking", "runs", 1, default=3)

        level = self.get("logging", "level", "INFO")
        if not isinstance(level, str) or level.upper() not in (
            "DEBUG",
            "INFO",
            "WARNING",
            "ERROR",
            "CRITICAL",
        ):
            raise ValueError(f"Invalid logging.level: {level!r}")
        self.resolve_path(self.get("logging", "directory", "logs"))

        # Validate frame dimensions
        width, height = self.frame_size

        if (
            type(width) is not int
            or type(height) is not int
            or width <= 0
            or height <= 0
        ):
            raise ValueError("Invalid frame dimensions")

        # Validate detection thresholds
        for key in ("confidence", "iou"):
            value = self.get("model", key)

            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or not 0 < value <= 1
            ):
                raise ValueError(f"Invalid model threshold: {key}")

        # Validate model image size
        image_size = self.get("model", "image_size")

        if type(image_size) is not int or image_size <= 0:
            raise ValueError("Invalid model image size")

        # Validate trajectory capacity
        max_points = self.get("trajectory", "max_points")

        if type(max_points) is not int or max_points < 2:
            raise ValueError("Invalid trajectory capacity")

        # Validate zone definitions
        if not isinstance(self.zones, list):
            raise TypeError("Zones must be a list")

        if len(self.zones) < 2:
            raise ValueError("At least two zones are required")

        zone_names = set()

        for zone in self.zones:
            if not isinstance(zone, dict) or not all(
                key in zone for key in ("name", "points", "color")
            ):
                raise ValueError("Invalid zone definition")

            name = zone["name"]
            points = zone["points"]
            color = zone["color"]

            if not isinstance(name, str) or not name.strip():
                raise ValueError("Invalid zone name")
            if not isinstance(points, list) or not isinstance(color, list):
                raise TypeError(f"Invalid zone data: {name}")

            if name in zone_names:
                raise ValueError(f"Duplicate zone name: {name}")

            zone_names.add(name)

            if len(points) < 3:
                raise ValueError(f"Invalid polygon: {name}")

            for point in points:
                if not isinstance(point, (list, tuple)) or len(point) != 2:
                    raise ValueError(f"Invalid coordinate: {name}")

                x, y = point

                if (
                    type(x) is not int
                    or type(y) is not int
                    or not (0 <= x < width and 0 <= y < height)
                ):
                    raise ValueError(f"Zone outside frame: {name}")

            area_twice = sum(
                points[index][0] * points[(index + 1) % len(points)][1]
                - points[(index + 1) % len(points)][0] * points[index][1]
                for index in range(len(points))
            )
            if area_twice == 0:
                raise ValueError(f"Degenerate polygon: {name}")

            if len(color) != 3 or any(
                type(value) is not int or not 0 <= value <= 255 for value in color
            ):
                raise ValueError(f"Invalid zone color: {name}")
