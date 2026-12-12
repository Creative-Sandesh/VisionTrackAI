import numpy as np
import pytest

from src import video_writer


def test_writer_initialization_failure(tmp_path, monkeypatch):
    class ClosedWriter:
        released = False

        def isOpened(self):
            return False

        def release(self):
            self.released = True

    writer = ClosedWriter()
    monkeypatch.setattr(video_writer.cv2, "VideoWriter", lambda *args: writer)
    with pytest.raises(RuntimeError, match="Unable to initialize"):
        video_writer.AnnotatedVideoWriter(tmp_path / "video.mp4", 15, (16, 16))
    assert writer.released


def test_writer_validates_frame_size_and_closes(tmp_path, monkeypatch):
    class OpenWriter:
        def __init__(self):
            self.frames = 0
            self.released = False

        def isOpened(self):
            return True

        def write(self, frame):
            self.frames += 1

        def release(self):
            self.released = True

    backend = OpenWriter()
    monkeypatch.setattr(video_writer.cv2, "VideoWriter", lambda *args: backend)
    writer = video_writer.AnnotatedVideoWriter(tmp_path / "video.mp4", 15, (16, 16))
    with pytest.raises(ValueError, match="Invalid output frame dimensions"):
        writer.write(np.zeros((8, 8, 3), dtype=np.uint8))
    writer.write(np.zeros((16, 16, 3), dtype=np.uint8))
    writer.close()
    assert writer.frames_written == backend.frames == 1
    assert backend.released
