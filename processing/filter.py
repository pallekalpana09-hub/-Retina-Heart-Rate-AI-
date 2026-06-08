import numpy as np
from scipy.signal import butter, filtfilt


def bandpass_filter(signal, low=0.75, high=3.0, fs=30):

    if signal is None:
        return np.array([])

    signal = np.array(signal)

    # 🔥 SAFETY CHECK (IMPORTANT FIX)
    if len(signal) < 20:
        return signal

    nyq = 0.5 * fs
    low_cut = low / nyq
    high_cut = high / nyq

    b, a = butter(2, [low_cut, high_cut], btype='band')

    try:
        filtered = filtfilt(b, a, signal)
    except Exception:
        # fallback if filter fails
        return signal

    return filtered