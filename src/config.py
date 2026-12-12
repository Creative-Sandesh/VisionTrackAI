
import yaml

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class AppConfig:

    def __init__(self, config_path="configs/app.yaml"):

        # Resolve configuration path
        self.config_path = self.resolve_path(config_path)

        # Validate configuration file
        if not self.config_path.is_file():
            raise FileNotFoundError(
                f"Configuration not found: {self.config_path}"
            )

        # Load YAML configuration
        with open(
            self.config_path,
            "r",
            encoding="utf-8"
        ) as file:

            self.data = yaml.safe_load(file)

        self.validate()

    @staticmethod
    def resolve_path(path):

        # Resolve paths relative to project root
        path = Path(path)

        if not path.is_absolute():
            path = PROJECT_ROOT / path

        return path.resolve()

    def get(self, section, key, default=None):

        # Retrieve configuration value
        return self.data.get(section, {}).get(
            key,
            default
        )

    def set(self, section, key, value):

        # Override configuration value
        self.data.setdefault(section, {})[key] = value

    @property
    def frame_size(self):

        return (
            self.get("video", "width"),
            self.get("video", "height")
        )

    @property
    def video_path(self):

        return self.resolve_path(
            self.get("video", "source")
        )

    @property
    def output_dir(self):

        return self.resolve_path(
            self.get("output", "directory")
        )

    @property
    def zones(self):

        return self.data["zones"]

    def validate(self):

        # Validate configuration structure
        if not isinstance(self.data, dict):
            raise ValueError("Invalid YAML configuration")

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
            "zones"
        ]

        for section in required_sections:

            if section not in self.data:
                raise ValueError(
                    f"Missing configuration section: {section}"
                )

            if section != "zones":
                if not isinstance(self.data[section], dict):
                    raise ValueError(
                        f"Invalid section: {section}"
                    )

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
                not isinstance(value, (int, float))
                or not 0 < value <= 1
            ):
                raise ValueError(
                    f"Invalid model threshold: {key}"
                )

        # Validate model image size
        image_size = self.get("model", "image_size")

        if type(image_size) is not int or image_size <= 0:
            raise ValueError("Invalid model image size")

        # Validate trajectory capacity
        max_points = self.get(
            "trajectory",
            "max_points"
        )

        if type(max_points) is not int or max_points < 2:
            raise ValueError("Invalid trajectory capacity")

        # Validate zone definitions
        if not isinstance(self.zones, list):
            raise ValueError("Zones must be a list")

        if len(self.zones) < 2:
            raise ValueError(
                "At least two zones are required"
            )

        zone_names = set()

        for zone in self.zones:

            name = zone["name"]
            points = zone["points"]
            color = zone["color"]

            if name in zone_names:
                raise ValueError(
                    f"Duplicate zone name: {name}"
                )

            zone_names.add(name)

            if len(points) < 3:
                raise ValueError(
                    f"Invalid polygon: {name}"
                )

            for point in points:

                if len(point) != 2:
                    raise ValueError(
                        f"Invalid coordinate: {name}"
                    )

                x, y = point

                if not (0 <= x < width and 0 <= y < height):
                    raise ValueError(
                        f"Zone outside frame: {name}"
                    )

            if len(color) != 3 or any(
                type(value) is not int
                or not 0 <= value <= 255
                for value in color
            ):
                raise ValueError(
                    f"Invalid zone color: {name}"
                )
