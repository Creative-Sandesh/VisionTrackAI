import json
import sys

import benchmark


def test_missing_weights_are_reported_without_download(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"test")
    monkeypatch.setattr(benchmark, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark.py",
            "--video",
            str(video),
            "--output",
            str(tmp_path / "results"),
            "--models",
            "s640",
            "--frames",
            "3",
            "--warmup",
            "1",
            "--runs",
            "1",
        ],
    )
    assert benchmark.main() == 2
    session = next((tmp_path / "results").iterdir())
    data = json.loads((session / "benchmark.json").read_text(encoding="utf-8"))
    assert data["results"][0]["status"] == "missing_weights"
    assert (session / "benchmark.csv").is_file()
