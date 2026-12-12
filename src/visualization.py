import cv2


def draw_label(
    frame,
    text,
    position,
    background=(0, 180, 0),
    text_color=(255, 255, 255),
    font_scale=0.6,
    thickness=1,
    padding=5,
):
    font = cv2.FONT_HERSHEY_SIMPLEX

    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, font_scale, thickness
    )
    x, y = position
    height, width = frame.shape[:2]

    x = max(0, min(x, width - text_width - 2 * padding))

    y = max(text_height + padding, min(y, height - baseline - padding - 1))

    cv2.rectangle(
        frame,
        (x, y - text_height - padding),
        (x + text_width + 2 * padding, y + baseline + padding),
        background,
        -1,
    )
    cv2.putText(
        frame,
        text,
        (x + padding, y),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def get_track_color(track_id):

    if track_id is None:
        return (128, 128, 128)

    return (
        (track_id * 37) % 156 + 100,
        (track_id * 17) % 156 + 100,
        (track_id * 29) % 156 + 100,
    )
