
# -------------------------------
# Ollama Knee Physio Chatbot API
# -------------------------------

from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import ollama

# -------------------------------
# Create FastAPI App
# -------------------------------

app = FastAPI()

# -------------------------------
# Enable CORS (for HTML/JS calls)
# -------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # allow all for testing
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------------
# Safety Red Flags
# -------------------------------

RED_FLAGS = [
    "swelling",
    "acl",
    "ligament",
    "tear",
    "fracture",
    "severe pain",
    "meniscus",
    "injury"
]


def safety_check(msg: str):
    msg = msg.lower()
    return any(word in msg for word in RED_FLAGS)


# -------------------------------
# Physio System Prompt
# -------------------------------

SYSTEM_PROMPT = """
You are a Knee Physiotherapy Assistant.

Guidelines:
- Only answer knee exercise or rehab related questions.
- Do NOT diagnose injuries.
- Do NOT prescribe medicines.
- If swelling or severe pain → advise doctor visit.
- Reply in short bullet points.
- Keep answers under 80 words.
"""


# -------------------------------
# Warm-Start Model (IMPORTANT)
# -------------------------------

print("🔄 Warming up Ollama model...")

ollama.chat(
    model="phi3",   # Change if using another model
    messages=[{"role": "user", "content": "Hello"}]
)

print("✅ Model ready.")


# -------------------------------
# Request Schema
# -------------------------------

class ChatRequest(BaseModel):
    message: str


# -------------------------------
# Chat Endpoint
# -------------------------------

@app.post("/chat")
def chat(req: ChatRequest):

    user_msg = req.message

    # ---- Safety Layer ----
    if safety_check(user_msg):
        return {
            "reply": (
                "⚠️ This may indicate a serious knee injury.\n"
                "Please stop exercising and consult an orthopedic specialist."
            )
        }

    # ---- LLM Call ----
    response = ollama.chat(
        model="phi3",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg}
        ],
        options={
            "num_predict": 120,   # limit response length
            "temperature": 0.4    # more factual, less random
        }
    )

    reply = response["message"]["content"]

    return {
        "reply": reply
    }


# -------------------------------
# Health Check Route
# -------------------------------

@app.get("/")
def root():
    return {"status": "Knee Physio Ollama API Running"}

