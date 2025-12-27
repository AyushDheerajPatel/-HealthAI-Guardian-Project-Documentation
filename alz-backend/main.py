from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib
import numpy as np
import google.generativeai as genai
import json
import re

# ================= GEMINI CONFIG =================
genai.configure(api_key="AIzaSyB8KJF8htqq7Q6Ozx2MqXW9Rq04o6grx_M")
gemini_model = genai.GenerativeModel("models/gemini-pro-latest")

# ================= LOAD ML MODELS =================
model = joblib.load("alz_cognitive_model.pkl")
scaler = joblib.load("scaler.pkl")
label_encoder = joblib.load("label_encoder.pkl")

# ================= FASTAPI APP =================
app = FastAPI(title="HealthAI Guardian API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================= INPUT MODEL =================
class CognitiveInput(BaseModel):
    age: float = Field(..., ge=0, le=120)
    educ: float = Field(..., ge=0, le=25)
    ses: float = Field(..., ge=1, le=5)
    mmse: float = Field(..., ge=0, le=30)
    cdr: float = Field(..., ge=0, le=3)

@app.get("/")
def root():
    return {"message": "HealthAI Guardian Running"}

# ================= PREDICTION ROUTE =================
@app.post("/predict")
def predict(data: CognitiveInput):
    X = np.array([[data.age, data.educ, data.ses, data.mmse, data.cdr]])
    X_scaled = scaler.transform(X)

    probs = model.predict_proba(X_scaled)[0]
    idx = int(np.argmax(probs))
    label = label_encoder.inverse_transform([idx])[0]

    prob_dict = {
        label_encoder.inverse_transform([i])[0]: float(p)
        for i, p in enumerate(probs)
    }

    if label == "Nondemented":
        risk = "Low"
        advice = "Continue healthy habits and yearly screening."
    elif label == "Converted":
        risk = "Medium"
        advice = "Consult a neurologist within 1–3 months."
    else:
        risk = "High"
        advice = "Immediate medical consultation required."

    explanation = f"MMSE={data.mmse}, CDR={data.cdr}, Risk={risk}"

    return {
        "predicted_class": label,
        "probabilities": prob_dict,
        "risk_level": risk,
        "recommendation": advice,
        "explanation": explanation
    }

# ================= GEMINI AI MMSE SELF TEST =================
@app.get("/selftest")
def selftest():
    prompt = """
    Generate MINI MENTAL STATE EXAMINATION test as VALID JSON ONLY.

    {
      "orientation": [{"question": "", "type": "text"}],
      "memory": [{"question": "", "type": "text"}],
      "attention": [{"question": "", "type": "text"}],
      "recall": [{"question": "", "type": "text"}],
      "language": [{"question": "", "type": "text"}],
      "visuospatial": [{"question": "", "type": "confirm"}]
    }
    """

    try:
        res = gemini_model.generate_content(prompt)
        raw = re.sub(r"```(?:json)?|```", "", res.text).strip()
        parsed = json.loads(raw)

        return {"mmse_test": parsed, "source": "Gemini AI"}

    except Exception as e:
        return {"error": str(e)}

# ================= GEMINI AI AUTO MMSE SCORING =================
class SelfMMSEInput(BaseModel):
    questions: list
    answers: list

@app.post("/score-self-mmse")
def score_self_mmse(data: SelfMMSEInput):
    prompt = f"""
    You are a clinical neuropsychologist.
    Score the following MMSE answers as:
    1 = Correct
    0 = Incorrect

    Return ONLY a VALID JSON list of 0s and 1s.
    Do NOT include any explanation or text.

    Questions:
    {data.questions}

    Answers:
    {data.answers}
    """

    try:
        res = gemini_model.generate_content(prompt)

        raw = re.sub(r"```(?:json)?|```", "", res.text).strip()
        scores = json.loads(raw)

        total_mmse = sum(scores)

        return {
            "scores": scores,
            "mmse": total_mmse,
            "source": "Gemini AI"
        }

    except Exception as e:
        return {
            "error": "AI scoring failed",
            "details": str(e)
        }
