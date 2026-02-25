from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import subprocess
import sys

import mediapipe as mp
print(mp.__version__)
print(hasattr(mp, "solutions"))


app = FastAPI()


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {"message": "Physio AI Backend Running"}


@app.get("/start-exercise/{exercise}")

def start_exercise(exercise: str):

    if exercise == "mini_squat":

        subprocess.Popen([
            sys.executable,
            "mini_squat_form.py"
        ])

        return {"status": "Mini Squat session started"}

    return {"status": "Exercise not supported"}
