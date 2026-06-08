import numpy as np

def calculate_ear(eye):
    # eye = list of (x,y) points

    A = np.linalg.norm(np.array(eye[1]) - np.array(eye[4]))
    B = np.linalg.norm(np.array(eye[2]) - np.array(eye[3]))
    C = np.linalg.norm(np.array(eye[0]) - np.array(eye[2]))

    if C == 0:
        return 0

    ear = (A + B) / (2.0 * C)
    return ear