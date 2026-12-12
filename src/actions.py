import numpy as np


def is_hand_raised(keypoints, threshold=0.5):

    arms = [
        (5, 9),
        (6, 10)
    ]

    valid_arms = 0

    for shoulder_idx, wrist_idx in arms:

        shoulder = keypoints[shoulder_idx]
        wrist = keypoints[wrist_idx]

        # Validate keypoint confidence
        if min(shoulder[2], wrist[2]) < threshold:
            continue

        valid_arms += 1

        # Check wrist position relative to shoulder
        if wrist[1] < shoulder[1]:
            return True

    # Insufficient pose information
    if valid_arms < 2:
        return None

    return False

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

def get_joint_angle(
    keypoints,
    indices,
    threshold=0.5
):

    a, b, c = [
        keypoints[index]
        for index in indices
    ]

    if min(a[2], b[2], c[2]) < threshold:
        return None

    return calculate_angle(a, b, c)
    
def is_sitting(keypoints):

    sides = [
        ((5, 11, 13), (11, 13, 15)),
        ((6, 12, 14), (12, 14, 16))
    ]

    valid_sides = 0

    for hip_indices, knee_indices in sides:

        hip_angle = get_joint_angle(
            keypoints,
            hip_indices
        )

        knee_angle = get_joint_angle(
            keypoints,
            knee_indices
        )

        if hip_angle is None or knee_angle is None:
            continue

        valid_sides += 1

        if (
            60 <= hip_angle <= 120
            and 60 <= knee_angle <= 120
        ):
            return True

    if valid_sides == 0:
        return None

    return False


def is_standing(keypoints):

    sides = [
        ((5, 11, 13), (11, 13, 15)),
        ((6, 12, 14), (12, 14, 16))
    ]

    valid_sides = 0

    for hip_indices, knee_indices in sides:

        hip_angle = get_joint_angle(
            keypoints,
            hip_indices
        )

        knee_angle = get_joint_angle(
            keypoints,
            knee_indices
        )

        if hip_angle is None or knee_angle is None:
            continue

        valid_sides += 1

        if hip_angle >= 150 and knee_angle >= 155:
            return True

    if valid_sides == 0:
        return None

    return False

def is_reaching(keypoints, threshold=0.5):

    arms = [
        (5, 7, 9),
        (6, 8, 10)
    ]

    valid_arms = 0

    for shoulder_idx, elbow_idx, wrist_idx in arms:

        shoulder = keypoints[shoulder_idx]
        elbow = keypoints[elbow_idx]
        wrist = keypoints[wrist_idx]

        if min(
            shoulder[2],
            elbow[2],
            wrist[2]
        ) < threshold:
            continue

        angle = calculate_angle(
            shoulder,
            elbow,
            wrist
        )

        if angle is None:
            continue

        valid_arms += 1

        upper_arm = np.linalg.norm(
            shoulder[:2] - elbow[:2]
        )

        forearm = np.linalg.norm(
            elbow[:2] - wrist[:2]
        )

        arm_length = upper_arm + forearm

        if arm_length < 1e-6:
            continue

        horizontal_extension = (
            abs(wrist[0] - shoulder[0])
            / arm_length
        )

        if (
            angle >= 145
            and horizontal_extension >= 0.6
        ):
            return True

    if valid_arms == 0:
        return None

    return False