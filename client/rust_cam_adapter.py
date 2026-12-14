import rust_fast_capture
import numpy as np


class RustCameraAdapter:
    def __init__(self, output_idx=0, output_color="BGRA", affinity_mask=0x0F00):
        self.engine = rust_fast_capture.FastCaptureEngine(output_idx, int(affinity_mask))
        self.width = 640
        self.height = 640
        self.output_color = output_color

    def start(self, region=None, target_fps=90):
        if hasattr(self.engine, "set_paused"):
            self.engine.set_paused(False)

    def stop(self):
        if hasattr(self.engine, "set_paused"):
            self.engine.set_paused(True)

    def grab(self, region=None):
        b = self.engine.grab_latest()
        if b is not None:
            return np.frombuffer(b, dtype=np.uint8).reshape((640, 640, 4))
        return None

    def get_latest_frame(self):
        return self.grab()

    def release(self):
        self.engine.stop()
