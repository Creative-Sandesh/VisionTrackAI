from collections import deque



class PerformanceMonitor:
    def __init__(self, window_size=120, warmup_frames=10):
        self.frame_times = deque(maxlen=window_size)
        self.warmup_frames = warmup_frames
        self.total_frames = 0
        self.measured_frames =0
        self.total_time = 0.0
    
    def update(self,elapsed):
        self.total_frames +=1
        if self.total_frames <= self.warmup_frames:
            return
        if elapsed <=0:
             return
        
        self.frame_times.append(elapsed)
        self.measured_frames +=1
        self.total_time += elapsed
    
    @property
    def fps(self):
        if not self.frame_times:
            return 0.0
        
        return len(self.frame_times) / sum(self.frame_times)
    
    @property
    def latency(self):
        if not self.frame_times:
            return 0.0
        
        return (sum(self.frame_times)/len(self.frame_times)) *1000

    @property
    def average_fps(self):
        if self.total_time <=0:
            return 0.0
        return self.measured_frames/self.total_time
