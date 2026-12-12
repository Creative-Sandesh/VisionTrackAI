import numpy as np


def is_hand_raised(
    keypoints: np.ndarray,
    threshold: float = 0.5
):

    left_shoulder = keypoints[5]
    right_shoulder = keypoints[6]

    left_wrist = keypoints[9]
    right_wrist = keypoints[10]

    left_valid = (
        left_shoulder[2] >= threshold
        and left_wrist[2] >= threshold
    )

    right_valid = (
        right_shoulder[2] >= threshold
        and right_wrist[2] >= threshold
    )

    left_raised = (
        left_valid
        and left_wrist[1] < left_shoulder[1]
    )

    right_raised = (
        right_valid
        and right_wrist[1] < right_shoulder[1]
    )

    if left_raised or right_raised:
        return True

    if left_valid and right_valid:
        return False

    return None

def classify_action(keypoints: np.ndarray) -> str:
    rasied = is_hand_raised(keypoints)

    if rasied is True:
        return "Hand Raised"
    
    if rasied is None:
        return "Unknown"
    return "Hands Not Raised"

def calculate_angle(a,b,c):
    a= np.asarray(a,dtype=float)[:2]
    b= np.asarray(b,dtype=float)[:2]
    c= np.asarray(c,dtype=float)[:2]
    
    ba = a-b
    bc = c-b
    
    denominator = (
        np.linalg.norm(ba) * np.linalg.norm(bc)
    )
    
    if denominator < 1e-9:
        return None
    
    cosine = np.dot(ba,bc)/ denominator
    cosine = np.clip(cosine, -1.0,1.0)
    angle = np.degrees(np.arccos(cosine))
    return float(angle)
    