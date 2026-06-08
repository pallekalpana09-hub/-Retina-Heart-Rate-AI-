import numpy as np


def calculate_bpm(signal, fs=30):
    """
    Estimate BPM using FFT peak frequency
    """

    if signal is None or len(signal) < 30:
        return 0

    signal = np.array(signal)

    # Remove DC component
    signal = signal - np.mean(signal)

    fft = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(len(signal), d=1/fs)

    # Ignore very low frequencies
    idx = np.argmax(np.abs(fft[1:])) + 1

    freq = freqs[idx]
    bpm = freq * 60

    # Valid human range
    if 40 <= bpm <= 180:
        return int(bpm)

    return 0