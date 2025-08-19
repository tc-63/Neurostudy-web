import os, json
from typing import List, Optional
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o-mini")

app = FastAPI(title="NeuroStudy Backend", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten later for security
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class Flashcard(BaseModel):
    id: str
    front: str
    back: str
    tags: List[str] = []

class QAItem(BaseModel):
    id: str
    question: str
    options: Optional[List[str]] = None
    answer: str
    explanation: Optional[str] = None

class FlashcardReq(BaseModel):
    text: str

class QuestionReq(BaseModel):
    topic: str
    n: int = 10

class SearchReq(BaseModel):
    query: str

RESPONSES_URL = "https://api.openai.com/v1/responses"

async def call_llm(prompt: str, json_mode: bool = False) -> str:
    if not OPENAI_API_KEY:
        return "Backend missing OPENAI_API_KEY"
    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"}
    payload = {"model": MODEL_NAME, "input": prompt}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(RESPONSES_URL, headers=headers, json=payload)
        r.raise_for_status()
        data = r.json()
        text = None
        if "output_text" in data:
            text = data["output_text"]
        elif "output" in data and isinstance(data["output"], list):
            try:
                text = data["output"][0]["content"][0]["text"]
            except Exception:
                pass
        if not text and "choices" in data:
            text = data["choices"][0]["message"]["content"]
        return text or ""

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/generate/flashcards", response_model=List[Flashcard])
async def generate_flashcards(req: FlashcardReq):
    schema = """
You are a medical education assistant. From the provided content, create high‑quality Anki‑style flashcards.
Return strict JSON: {"cards":[{"id":"UUID","front":"","back":"","tags":[""]}]}.
Use cloze deletions when helpful.
"""
    prompt = schema + "\nCONTENT:\n" + req.text + "\nReturn JSON now."
    result = await call_llm(prompt, json_mode=True)
    try:
        data = json.loads(result)
        cards = data.get("cards", [])
        return [Flashcard(**c) for c in cards]
    except Exception:
        return [Flashcard(id="1", front="Main point?", back=req.text[:200], tags=[])]

@app.post("/generate/questions", response_model=List[QAItem])
async def generate_questions(req: QuestionReq):
    schema = f"""
Create {req.n} USMLE/NBME‑style single‑best‑answer MCQs on: {req.topic}.
Return strict JSON: {"items":[{"id":"UUID","question":"","options":["A","B","C","D"],"answer":"A","explanation":""}]}.
Only one correct answer; explanations teach.
"""
    result = await call_llm(schema, json_mode=True)
    try:
        data = json.loads(result)
        items = data.get("items", [])
        return [QAItem(**q) for q in items]
    except Exception:
        return [QAItem(id="1", question=f"Placeholder question about {req.topic}?", options=["A","B","C","D"], answer="A", explanation="")]

@app.post("/search")
async def medical_search(req: SearchReq):
    system = "You are an expert clinical tutor. Answer with citations if you know them; otherwise clearly say so."
    prompt = f"{system}\nUSER QUESTION: {req.query}\nProvide a concise answer suitable for a med student."
    result = await call_llm(prompt, json_mode=False)
    return result

class OSCEReq(BaseModel):
    message: str
    case: Optional[str] = None

@app.post("/simulate/osce")
async def simulate_osce(req: OSCEReq):
    seed = req.case or "general_adult_primary_care"
    prompt = f"You are a standardized patient in an OSCE case: {seed}. Respond to the student message appropriately and succinctly.\nStudent: {req.message}\nPatient:"
    result = await call_llm(prompt, json_mode=False)
    return {"reply": result}
