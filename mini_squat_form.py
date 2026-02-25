import cv2
import mediapipe as mp
import numpy as np
import pygame
import threading
import os


os.environ["SDL_AUDIODRIVER"] = "directsound"
pygame.mixer.init()

def play_audio(file):

    def run():
        pygame.mixer.music.load(file)
        pygame.mixer.music.play()

    threading.Thread(target=run, daemon=True).start()



exercise = "mini_squat"
feedback = ""
last_spoken_feedback = ""

rep_count = 0
stage = "up"
goal_reps = 10

angle_buffer = []



def calculate_angle(a, b, c):

    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    ba = a - b
    bc = c - b

    cosine_angle = np.dot(ba, bc) / (
        np.linalg.norm(ba) * np.linalg.norm(bc)
    )

    angle = np.arccos(cosine_angle)
    return np.degrees(angle)




mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils
pose = mp_pose.Pose()

#cap = cv2.VideoCapture("demo_video.mp4")
cap = cv2.VideoCapture(0)

cv2.namedWindow("Physio AI", cv2.WINDOW_NORMAL)
cv2.setWindowProperty(
    "Physio AI",
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)



while cap.isOpened():

    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape

    tint = np.full(frame.shape, (20,30,50), dtype=np.uint8)
    frame = cv2.addWeighted(frame, 0.9, tint, 0.1, 0)

    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)

    if results.pose_landmarks:

        landmarks = results.pose_landmarks.landmark

        hip = [landmarks[24].x, landmarks[24].y]
        knee = [landmarks[26].x, landmarks[26].y]
        ankle = [landmarks[28].x, landmarks[28].y]



        raw_angle = calculate_angle(hip, knee, ankle)

        angle_buffer.append(raw_angle)
        if len(angle_buffer) > 5:
            angle_buffer.pop(0)

        angle = sum(angle_buffer) / len(angle_buffer)



        if angle > 165:
            feedback = "Bend your knees more"
        elif angle < 120:
            feedback = "Too deep unsafe"
        else:
            feedback = "Good form"



        if feedback != last_spoken_feedback:

            if feedback == "Bend your knees more":
                play_audio("bend.wav")

            elif feedback == "Good form":
                play_audio("good.wav")

            elif feedback == "Too deep unsafe":
                play_audio("deep.wav")

            last_spoken_feedback = feedback



        if angle < 150 and stage == "up":
            stage = "down"

        if angle > 165 and stage == "down":
            stage = "up"
            rep_count += 1

            play_audio("rep.wav")

            if rep_count == goal_reps:
                play_audio("goal.wav")



        mp_draw.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            mp_draw.DrawingSpec(color=(80,220,200), thickness=2, circle_radius=2),
            mp_draw.DrawingSpec(color=(80,220,200), thickness=2)
        )



    alpha = 0.8

    overlay = frame.copy()
    cv2.rectangle(overlay,(0,0),(w,35),(25,25,25),-1)
    frame = cv2.addWeighted(overlay,alpha,frame,1-alpha,0)

    cv2.putText(frame,
                f"AI Prediction : {feedback}",
                (20,25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0,255,180),
                2)


    overlay = frame.copy()
    cv2.rectangle(overlay,(20,60),(260,170),(35,35,35),-1)
    frame = cv2.addWeighted(overlay,alpha,frame,1-alpha,0)

    cv2.putText(frame,"EXERCISE",(40,95),
                cv2.FONT_HERSHEY_SIMPLEX,0.45,(180,255,220),1)

    cv2.putText(frame,"MINI SQUAT",(40,135),
                cv2.FONT_HERSHEY_SIMPLEX,0.75,(0,255,180),2)

 
    x1 = w - 260
    y1 = 60

    overlay = frame.copy()
    cv2.rectangle(overlay,(x1,y1),(x1+220,y1+70),(35,35,35),-1)
    frame = cv2.addWeighted(overlay,alpha,frame,1-alpha,0)

    cv2.putText(frame,"STATUS",(x1+15,y1+25),
                cv2.FONT_HERSHEY_SIMPLEX,0.45,(200,200,200),1)

    cv2.putText(frame,stage.upper(),(x1+15,y1+55),
                cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,180),2)

 
    y2 = y1 + 85
    overlay = frame.copy()
    cv2.rectangle(overlay,(x1,y2),(x1+220,y2+70),(35,35,35),-1)
    frame = cv2.addWeighted(overlay,alpha,frame,1-alpha,0)

    cv2.putText(frame,"REPS",(x1+15,y2+25),
                cv2.FONT_HERSHEY_SIMPLEX,0.45,(200,200,200),1)

    cv2.putText(frame,f"{rep_count}",(x1+15,y2+55),
                cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,180),2)

 
    y3 = y2 + 85
    overlay = frame.copy()
    cv2.rectangle(overlay,(x1,y3),(x1+220,y3+70),(35,35,35),-1)
    frame = cv2.addWeighted(overlay,alpha,frame,1-alpha,0)

    if results.pose_landmarks:
        cv2.putText(frame,"KNEE ANGLE",(x1+15,y3+25),
                    cv2.FONT_HERSHEY_SIMPLEX,0.45,(200,200,200),1)

        cv2.putText(frame,f"{int(angle)} deg",(x1+15,y3+55),
                    cv2.FONT_HERSHEY_SIMPLEX,0.75,(0,255,180),2)

 
    percent = int((rep_count/goal_reps)*100)
    percent = min(percent,100)

    bar_w = int(w * 0.8)
    bar_h = 4
    bar_x = int((w-bar_w)/2)
    bar_y = h - 20

    progress_w = int((percent/100)*bar_w)

    cv2.rectangle(frame,(bar_x,bar_y),
                  (bar_x+bar_w,bar_y+bar_h),
                  (60,60,60),-1)

    cv2.rectangle(frame,(bar_x,bar_y),
                  (bar_x+progress_w,bar_y+bar_h),
                  (255,160,60),-1)

    cv2.imshow("Physio AI", frame)

    if cv2.waitKey(25) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
