import cv2
import mediapipe as mp
import numpy as np
from collections import deque

# ---------------- MediaPipe Setup ----------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=0,   # Faster model
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6
)

# ---------------- Fullscreen Window ----------------
window_name = "Efficient Hand Gesture Detection"

cv2.namedWindow(window_name, cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty(
    window_name,
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)

# ---------------- Webcam Setup ----------------
cap = cv2.VideoCapture(0)

# Optional HD resolution for better fullscreen clarity
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# ---------------- Gesture Smoothing ----------------
gesture_buffer = deque(maxlen=5)

def fingers_up(hand_landmarks, handedness):
    lm = hand_landmarks.landmark
    fingers = []

    # Thumb (left/right handling)
    if handedness == "Right":
        fingers.append(lm[4].x < lm[3].x)
    else:
        fingers.append(lm[4].x > lm[3].x)

    # Other fingers
    tip_ids = [8, 12, 16, 20]
    for tip in tip_ids:
        fingers.append(lm[tip].y < lm[tip - 2].y)

    return fingers


def classify_gesture(fingers):
    if fingers == [False, False, False, False, False]:
        return "Fist ✊"
    elif fingers == [True, True, True, True, True]:
        return "Open Palm 🖐"
    elif fingers == [True, False, False, False, False]:
        return "Thumbs Up 👍"
    elif fingers == [False, True, False, False, False]:
        return "Pointing ☝"
    else:
        return "Unknown"


def smooth_gesture(gesture):
    gesture_buffer.append(gesture)
    return max(set(gesture_buffer), key=gesture_buffer.count)


# ---------------- Main Loop ----------------
while cap.isOpened():

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):

            handedness = results.multi_handedness[idx].classification[0].label

            fingers = fingers_up(hand_landmarks, handedness)
            gesture = classify_gesture(fingers)
            stable_gesture = smooth_gesture(gesture)

            # Draw landmarks
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Display gesture
            cv2.putText(frame,
                        f"Gesture: {stable_gesture}",
                        (40, 80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.5, (0, 255, 0), 3)

    # -------- Fullscreen Display --------
    cv2.imshow(window_name, frame)

    # ESC to exit
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()