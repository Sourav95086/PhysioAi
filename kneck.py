import cv2
import mediapipe as mp
import numpy as np
import time
import math

# ---------------- MediaPipe Setup ----------------
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# Optional: Higher resolution for fullscreen clarity
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# ---------------- Fullscreen Window ----------------
window_name = "Neck Rehab AI"

cv2.namedWindow(window_name, cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty(
    window_name,
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)

# ---------------- Exercise Sequence ----------------
sequence = [
    "RIGHT", "CENTER",
    "LEFT", "CENTER",
    "DOWN", "NORMAL",
    "UP", "NORMAL"
]

current_step = 0
rep_count = 0

HOLD_TIME = 5
hold_start = None

# ---------------- Calibration ----------------
neutral_vertical = None
calibrated = False
calibration_start = time.time()

# ---------------- Thresholds ----------------
TURN_THRESHOLD = 25
VERTICAL_THRESHOLD = 20

# ---------------- Colors ----------------
NEON_GREEN = (180, 255, 0)
WHITE = (255, 255, 255)
DARK = (40, 40, 40)
YELLOW = (0, 255, 255)
ORANGE = (0, 165, 255)
RED = (0, 0, 255)

# ---------------- Angle Function ----------------
def calculate_horizontal_angle(nose, shoulder_center):
    dx = nose[0] - shoulder_center[0]
    dy = shoulder_center[1] - nose[1]
    return math.degrees(math.atan2(dx, dy))


# ---------------- AI Feedback ----------------
def ai_feedback(l_pt, r_pt, angle):

    shoulder_width = np.linalg.norm(l_pt - r_pt)
    abs_angle = abs(angle)

    if shoulder_width < 120:
        return "Come Closer", YELLOW

    if abs_angle < 15:
        return "Bend More", YELLOW

    elif 15 <= abs_angle <= 35:
        return "Safe Zone", NEON_GREEN

    elif 35 < abs_angle <= 50:
        return "Move Slowly", ORANGE

    else:
        return "Danger Zone", RED


# ---------------- Direction Detection ----------------
def get_direction(landmarks, w, h):

    global neutral_vertical, calibrated

    nose = landmarks[mp_pose.PoseLandmark.NOSE.value]
    l_sh = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
    r_sh = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]

    if l_sh.visibility < 0.5 or r_sh.visibility < 0.5:
        return "SHOULDERS_NOT_VISIBLE", 0, 0, None, None

    nose_pt = np.array([nose.x*w, nose.y*h])
    l_pt = np.array([l_sh.x*w, l_sh.y*h])
    r_pt = np.array([r_sh.x*w, r_sh.y*h])

    shoulder_center = (l_pt + r_pt) / 2
    angle = calculate_horizontal_angle(nose_pt, shoulder_center)

    if not calibrated:
        neutral_vertical = nose_pt[1]
        return "CALIBRATING", angle, 0, l_pt, r_pt

    vertical_diff = nose_pt[1] - neutral_vertical

    if angle > TURN_THRESHOLD:
        direction = "RIGHT"
    elif angle < -TURN_THRESHOLD:
        direction = "LEFT"
    elif vertical_diff > VERTICAL_THRESHOLD:
        direction = "DOWN"
    elif vertical_diff < -VERTICAL_THRESHOLD:
        direction = "UP"
    else:
        direction = "CENTER"

    return direction, angle, vertical_diff, l_pt, r_pt


# ---------------- UI DRAW ----------------
def draw_ui(frame,
            feedback,
            direction,
            target,
            angle,
            hold_time,
            reps,
            progress):

    h, w, _ = frame.shape

    # TOP FEEDBACK
    cv2.rectangle(frame, (0, 0), (w, 70), DARK, -1)
    cv2.putText(frame,
                f"AI Feedback : {feedback}",
                (30, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1, NEON_GREEN, 2)

    # LEFT PANEL
    cv2.rectangle(frame, (30, 100), (350, 300), DARK, -1)

    cv2.putText(frame, "NECK SESSION",
                (50, 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, WHITE, 1)

    cv2.putText(frame,
                f"Direction : {direction}",
                (50, 190),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, NEON_GREEN, 2)

    cv2.putText(frame,
                f"Target : {target}",
                (50, 240),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, NEON_GREEN, 2)

    # RIGHT PANEL
    cv2.rectangle(frame, (w-350, 100), (w-30, 330), DARK, -1)

    cv2.putText(frame, "ANGLE",
                (w-320, 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, WHITE, 1)

    cv2.putText(frame,
                f"{round(angle,1)} deg",
                (w-320, 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, NEON_GREEN, 2)

    cv2.putText(frame, "HOLD",
                (w-320, 230),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, WHITE, 1)

    cv2.putText(frame,
                f"{hold_time}s",
                (w-320, 270),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, NEON_GREEN, 2)

    cv2.putText(frame, "REPS",
                (w-320, 310),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, WHITE, 1)

    cv2.putText(frame,
                f"{reps}/3",
                (w-200, 310),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, NEON_GREEN, 2)

    # PROGRESS BAR
    bar_x1 = 80
    bar_x2 = w - 80
    bar_y = h - 50

    cv2.rectangle(frame,
                  (bar_x1, bar_y),
                  (bar_x2, bar_y + 25),
                  (80, 80, 80), -1)

    progress_width = int((bar_x2 - bar_x1) * progress)

    cv2.rectangle(frame,
                  (bar_x1, bar_y),
                  (bar_x1 + progress_width, bar_y + 25),
                  NEON_GREEN, -1)


# ---------------- MAIN LOOP ----------------
while cap.isOpened():

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    # Calibration
    if not calibrated:
        elapsed = time.time() - calibration_start
        remaining = max(0, int(3 - elapsed))

        cv2.putText(frame,
                    f"Calibrating... Stay Neutral ({remaining})",
                    (40, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, YELLOW, 2)

        if elapsed >= 3:
            calibrated = True

    if results.pose_landmarks:

        mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )

        direction, angle, vdiff, l_pt, r_pt = get_direction(
            results.pose_landmarks.landmark, w, h
        )

        if direction == "SHOULDERS_NOT_VISIBLE":
            feedback_msg = "Show Shoulders Clearly"
        else:
            feedback_msg, _ = ai_feedback(l_pt, r_pt, angle)

        if calibrated:

            target = sequence[current_step]
            target_check = "CENTER" if target == "NORMAL" else target

            if direction == target_check:

                if hold_start is None:
                    hold_start = time.time()

                elapsed = time.time() - hold_start
                remaining = max(0, HOLD_TIME - int(elapsed))

                if elapsed >= HOLD_TIME:
                    current_step += 1
                    hold_start = None

                    if current_step == len(sequence):
                        rep_count += 1
                        current_step = 0

            else:
                hold_start = None
                remaining = HOLD_TIME

            progress = current_step / len(sequence)

            draw_ui(frame,
                    feedback_msg,
                    direction,
                    target,
                    angle,
                    remaining,
                    rep_count,
                    progress)

    if rep_count >= 3:
        cv2.putText(frame,
                    "Exercise Complete!",
                    (100, 500),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.3, RED, 3)

    cv2.imshow(window_name, frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()