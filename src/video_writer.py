
import cv2

from pathlib import Path


class AnnotatedVideoWriter:

    def __init__(
        self,
        output_path,
        fps,
        frame_size
    ):

        # Create output directory
        self.output_path = Path(output_path)

        self.output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # Configure MP4 video codec
        fourcc = cv2.VideoWriter_fourcc(
            *"mp4v"
        )

        self.writer = cv2.VideoWriter(
            str(self.output_path),
            fourcc,
            fps,
            frame_size
        )

        # Validate video writer
        if not self.writer.isOpened():

            self.writer.release()

            raise RuntimeError(
                "Unable to initialize video writer"
            )

        self.frame_size = frame_size
        self.frames_written = 0

    def write(self, frame):

        # Validate frame dimensions
        height, width = frame.shape[:2]

        if (width, height) != self.frame_size:

            raise ValueError(
                "Invalid output frame dimensions"
            )

        # Save annotated frame
        self.writer.write(frame)

        self.frames_written += 1

    def close(self):

        # Release video resources
        self.writer.release()
