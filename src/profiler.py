"""Low-overhead timing for video pipeline stages."""

from collections import defaultdict
from contextlib import contextmanager
from time import perf_counter

import torch

STAGES = (
    "video_decoding",
    "preprocessing",
    "inference_tracking",
    "gpu_to_cpu_transfer",
    "pose_processing",
    "behavior_recognition",
    "zone_dwell_analytics",
    "trajectory_tracking",
    "visualization",
    "event_logging",
    "video_encoding",
    "display",
)


class StageProfiler:
    def __init__(self, enabled=True, warmup_frames=10, synchronize_cuda=True):
        self.enabled = enabled
        self.warmup_frames = warmup_frames
        self.synchronize_cuda = synchronize_cuda
        self.started_at = perf_counter()
        self.total_frames = 0
        self.measured_frames = 0
        self.frame_seconds = 0.0
        self.stage_seconds = defaultdict(float)
        self.stage_counts = defaultdict(int)
        self._frame_started_at = None
        self._first_frame_at = None
        self._last_frame_end_at = None
        try:
            self.cuda_available = torch.cuda.is_available()
            if self.cuda_available:
                torch.cuda.reset_peak_memory_stats()
        except RuntimeError:
            self.cuda_available = False

    def start_frame(self):
        self._frame_started_at = perf_counter()
        if self._first_frame_at is None:
            self._first_frame_at = self._frame_started_at

    def end_frame(self):
        if self._frame_started_at is None:
            raise RuntimeError("No frame timing is active")
        self._last_frame_end_at = perf_counter()
        elapsed = self._last_frame_end_at - self._frame_started_at
        self._frame_started_at = None
        self.total_frames += 1
        if self.total_frames > self.warmup_frames:
            self.measured_frames += 1
            self.frame_seconds += elapsed
        return elapsed

    def discard_frame(self):
        self._frame_started_at = None

    def record(self, stage, elapsed):
        if stage not in STAGES:
            raise ValueError(f"Unknown profiling stage: {stage}")
        if (
            self.enabled
            and self._frame_started_at is not None
            and self.total_frames >= self.warmup_frames
        ):
            self.stage_seconds[stage] += elapsed
            self.stage_counts[stage] += 1

    @contextmanager
    def measure(self, stage):
        if not self.enabled:
            yield
            return
        sync = (
            self.cuda_available
            and self.synchronize_cuda
            and stage in ("inference_tracking", "gpu_to_cpu_transfer")
        )
        if sync:
            torch.cuda.synchronize()
        started = perf_counter()
        try:
            yield
        finally:
            if sync:
                torch.cuda.synchronize()
            self.record(stage, perf_counter() - started)

    def summary(self):
        execution = perf_counter() - self.started_at
        frame_wall = (
            self._last_frame_end_at - self._first_frame_at
            if self._first_frame_at is not None and self._last_frame_end_at is not None
            else 0.0
        )
        gpu = {"allocated_mb": None, "peak_allocated_mb": None}
        if self.cuda_available:
            gpu = {
                "allocated_mb": round(torch.cuda.memory_allocated() / 1048576, 2),
                "peak_allocated_mb": round(
                    torch.cuda.max_memory_allocated() / 1048576, 2
                ),
            }
        return {
            "enabled": self.enabled,
            "warmup_frames": self.warmup_frames,
            "cuda_synchronized": self.cuda_available and self.synchronize_cuda,
            "total_processed_frames": self.total_frames,
            "measured_frames": self.measured_frames,
            "total_execution_sec": round(execution, 4),
            "end_to_end_fps": round(self.measured_frames / self.frame_seconds, 2)
            if self.frame_seconds
            else 0.0,
            "overall_fps_including_warmup": round(self.total_frames / frame_wall, 2)
            if frame_wall
            else 0.0,
            "average_frame_latency_ms": round(
                self.frame_seconds * 1000 / self.measured_frames, 2
            )
            if self.measured_frames
            else 0.0,
            "stage_latency_ms": {
                stage: round(self.stage_seconds[stage] * 1000 / self.measured_frames, 2)
                if self.measured_frames
                else 0.0
                for stage in STAGES
            },
            "stage_samples": {stage: self.stage_counts[stage] for stage in STAGES},
            "gpu_memory": gpu,
        }
