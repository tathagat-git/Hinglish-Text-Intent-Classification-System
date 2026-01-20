from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import joblib
from pathlib import Path

# Base directory (src/)
BASE_DIR = Path(__file__).resolve().parent

# Load model artifacts
model = joblib.load(BASE_DIR / "intent_model.pkl")
vectorizer = joblib.load(BASE_DIR / "tfidf_vectorizer.pkl")

app = FastAPI(title="Hinglish Voice Intent Classifier")

# Allow frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class Query(BaseModel):
    text: str

@app.post("/predict")
def predict_intent(query: Query):
    vec = vectorizer.transform([query.text])
    intent = model.predict(vec)[0]
    return {"predicted_intent": intent}

# Serve frontend
@app.get("/", response_class=HTMLResponse)
def serve_frontend():
    html_path = BASE_DIR.parent / "templates" / "index.html"
    return html_path.read_text()
