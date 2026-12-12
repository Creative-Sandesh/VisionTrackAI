import pytest

from src.profiler import StageProfiler


def test_warmup_and_stage_latency(monkeypatch):
    monkeypatch.setattr("src.profiler.torch.cuda.is_available", lambda: False)
    profiler = StageProfiler(warmup_frames=1)
    profiler.start_frame()
    profiler.record("inference_tracking", 0.1)
    profiler.end_frame()
    profiler.start_frame()
    profiler.record("inference_tracking", 0.02)
    profiler.record("inference_tracking", 0.01)
    profiler.end_frame()
    summary = profiler.summary()
    assert summary["total_processed_frames"] == 2
    assert summary["measured_frames"] == 1
    assert summary["stage_latency_ms"]["inference_tracking"] == pytest.approx(30)
    assert summary["stage_samples"]["inference_tracking"] == 2
    assert summary["gpu_memory"]["peak_allocated_mb"] is None


def test_measure_and_invalid_stage(monkeypatch):
    monkeypatch.setattr("src.profiler.torch.cuda.is_available", lambda: False)
    profiler = StageProfiler(warmup_frames=0)
    profiler.start_frame()
    with profiler.measure("video_decoding"):
        pass
    profiler.end_frame()
    assert profiler.summary()["stage_samples"]["video_decoding"] == 1
    with pytest.raises(ValueError, match="Unknown profiling stage"):
        profiler.record("unknown", 0.1)
