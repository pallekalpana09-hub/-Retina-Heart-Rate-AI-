import numpy as np

class EfficientPhys:
    def __init__(self):
        self.signal_buffer = []

    def predict_signal(self, roi):
        # simple simulated rPPG signal (for now)
        val = np.mean(roi)

        noise = np.random.normal(0, 0.2)
        self.signal_buffer.append(val + noise)

        return np.array(self.signal_buffer[-150:])