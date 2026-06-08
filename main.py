import cv2
import numpy as np

from detection.facemesh_detector import FaceMeshDetector
from cnn.efficientphys import EfficientPhys
from processing.blink_detector import calculate_ear
from processing.filter import bandpass_filter
from processing.bpm import calculate_bpm
from utils.graph import create_graph


detector = FaceMeshDetector()
model = EfficientPhys()

cap = cv2.VideoCapture(0)

stable_bpm = 72
closed_frames = 0
signal = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (430, 320))

    canvas = np.ones((360, 760, 3), dtype=np.uint8) * 240

    landmarks = detector.detect_landmarks(frame)

    bpm = stable_bpm

    if landmarks:

        left_eye, right_eye = detector.get_eye_points(landmarks, frame.shape)

        all_points = left_eye + right_eye

        x = [p[0] for p in all_points]
        y = [p[1] for p in all_points]

        x1, y1 = max(min(x)-30, 0), max(min(y)-20, 0)
        x2, y2 = min(max(x)+30, frame.shape[1]), min(max(y)+25, frame.shape[0])

        eye_roi = frame[y1:y2, x1:x2]

        ear = calculate_ear(left_eye)

        if ear < 0.18:
            closed_frames += 1
        else:
            closed_frames = 0

        if closed_frames > 10:
            stable_bpm = 0
            signal = []
            model.signal_buffer.clear()

        else:
            raw_signal = model.predict_signal(eye_roi)
            filtered = bandpass_filter(raw_signal)
            new_bpm = calculate_bpm(filtered)

            if new_bpm != 0:
                stable_bpm = int(0.9 * stable_bpm + 0.1 * new_bpm)

            signal = filtered

    # UI
    canvas[10:330, 10:440] = frame

    cv2.putText(canvas, f"BPM: {stable_bpm}", (500, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 2)

    graph = create_graph(signal, "Signal")
    canvas[120:220, 500:720] = graph

    cv2.imshow("RETINA HEART RATE AI", canvas)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()