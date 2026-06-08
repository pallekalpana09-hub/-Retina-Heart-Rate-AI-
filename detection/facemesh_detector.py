import cv2
import mediapipe as mp

class FaceMeshDetector:
    def __init__(self):
        self.mp_face = mp.solutions.face_mesh
        self.face = self.mp_face.FaceMesh(refine_landmarks=True)

    def detect_landmarks(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face.process(rgb)

        if results.multi_face_landmarks:
            return results.multi_face_landmarks[0].landmark
        return None

    def get_eye_points(self, landmarks, shape):
        h, w = shape[:2]

        left_eye_idx = [33, 133, 160, 159, 158]
        right_eye_idx = [362, 385, 386, 387, 388]

        left_eye = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in left_eye_idx]
        right_eye = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in right_eye_idx]

        return left_eye, right_eye