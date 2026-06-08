import cv2
import numpy as np


def create_graph(signal, title="Signal"):
    graph = np.zeros((100, 220, 3), dtype=np.uint8)

    # border
    cv2.rectangle(graph, (0, 0), (219, 99), (120, 120, 120), 1)

    # title
    cv2.putText(graph, title, (60, 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    # empty signal check
    if signal is None or len(signal) < 5:
        return graph

    signal = np.array(signal[-100:])

    # normalize
    signal = signal - np.min(signal)
    max_val = np.max(signal)

    if max_val != 0:
        signal = signal / max_val

    signal = (signal * 60).astype(int)

    # draw line
    for i in range(1, len(signal)):
        cv2.line(
            graph,
            (i - 1, 85 - signal[i - 1]),
            (i, 85 - signal[i]),
            (0, 255, 0),
            1
        )

    return graph