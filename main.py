import logging
import os
from pathlib import Path
from urllib.error import URLError
import joblib
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.concurrency import run_in_threadpool
from PyPDF2.errors import PdfReadError
from pydantic import BaseModel
from typing import List
from fastapi.staticfiles import StaticFiles

from app.resume_parser     import extract_text_from_pdf
from app.matcher import match_resume, SBERT_AVAILABLE
from app.feature_extractor import extract_features_from_resume, features_to_model_input
from app.bias_detector     import detect_bias
from app.explainability    import explain_candidate
from app.feedback import generate_feedback
from app.input_validation import job_description_error, looks_like_resume

APP_DIR = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)
app = FastAPI(title="ResumeLens")
app.mount("/static/app/graphs", StaticFiles(directory=APP_DIR / "graphs"), name="graphs")


@app.get("/demo", include_in_schema=False)
def demo():
    return FileResponse(APP_DIR / "frontend/frontend/index.html")


def read_resume(file, job_description):
    job = job_description.strip()
    validation_error = job_description_error(job)
    if validation_error:
        raise HTTPException(422, validation_error)
    file.file.seek(0, 2)
    size = file.file.tell()
    file.file.seek(0)
    if not 0 < size <= 5 * 1024 * 1024:
        raise HTTPException(422, "Upload a PDF no larger than 5 MB.")
    try:
        text = extract_text_from_pdf(file).strip()
    except (PdfReadError, ValueError, OSError) as exc:
        raise HTTPException(422, "Upload a readable PDF resume.") from exc
    if not text:
        raise HTTPException(422, "This PDF has no selectable text. Upload a text-based resume.")
    if not looks_like_resume(text):
        raise HTTPException(422, "This PDF does not look like a resume. Upload a resume with at least two recognizable sections, such as Education, Experience, Skills, or Projects.")
    return text, job


# ── Load trained models ──────────────────────────────────────────────────────
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")

def load_model(filename):
    path = os.path.join(MODELS_DIR, filename)
    if not os.path.exists(path):
        return None
    try:
        return joblib.load(path)
    except (ValueError, ImportError, OSError) as exc:
        logger.warning("Could not load optional model %s: %s", filename, exc)
        return None

best_model     = load_model("best_model.pkl")
scaler         = load_model("scaler.pkl")
rf_model       = load_model("rf_model.pkl")
mlp_model      = load_model("mlp_model.pkl")
ensemble_model = load_model("ensemble_model.pkl")
tuned_rf_model = load_model("tuned_rf_model.pkl")

ALL_MODELS = {
    "best":     best_model,
    "rf":       rf_model,
    "mlp":      mlp_model,
    "ensemble": ensemble_model,
    "tuned_rf": tuned_rf_model,
}


# ════════════════════════════════════════════════════════════════════════════
# ENDPOINT 1 — Resume Match (DistilBERT powered)
# ════════════════════════════════════════════════════════════════════════════





@app.post("/match")
async def match_resume_endpoint(
    file: UploadFile = File(...),
    job_description: str = Form(...)
):
    resume_text, job = read_resume(file, job_description)
    return await run_in_threadpool(match_resume, resume_text, job)


# ════════════════════════════════════════════════════════════════════════════
# ENDPOINT 2 — Explainable AI
# ════════════════════════════════════════════════════════════════════════════

@app.post("/explain")
async def explain_endpoint(
    file: UploadFile = File(...),
    job_description: str = Form(...),
    ai_feedback: bool = Form(default=False),
):
    resume_text, job = read_resume(file, job_description)
    match_result = await run_in_threadpool(match_resume, resume_text, job)
    feedback = None
    feedback_error = None
    if ai_feedback:
        try:
            feedback = await run_in_threadpool(generate_feedback, resume_text, job, match_result)
        except (URLError, TimeoutError, ValueError, TypeError, KeyError, OSError) as exc:
            logger.warning("AI feedback unavailable: %s", type(exc).__name__)
            feedback_error = "AI feedback is temporarily unavailable. Your match results are still available."
    explanation  = explain_candidate(
        resume_text  = resume_text,
        match_score  = match_result["match_score"],
        model        = best_model,
        scaler       = scaler,
        save_graph   = False,
        graphs_dir   = os.path.join(os.path.dirname(__file__), "graphs")
    )
    return {
        "match_score":       match_result["match_score"],
        "matched_skills":    match_result["matched_skills"],
        "missing_skills":    match_result["missing_skills"],
        "score_breakdown":   match_result.get("score_breakdown", {}),
        "ai_feedback":       feedback,
        "ai_feedback_error": feedback_error,
        "bert_used":         match_result.get("bert_used", False),
        "performance_label": explanation["performance_label"],
        "positive_factors":  explanation["positive_factors"],
        "negative_factors":  explanation["negative_factors"],
        "advice":            explanation["advice"],
        "feature_values":    explanation["feature_values"],
        "shap_available":    explanation["shap_available"],
        "shap_values":       explanation["shap_values"][:5] if explanation["shap_available"] else [],
    }


# ════════════════════════════════════════════════════════════════════════════
# ENDPOINT 3 — Bias Detector
# ════════════════════════════════════════════════════════════════════════════

class CandidateInput(BaseModel):
    name:        str
    match_score: float
    resume_text: str

class BiasDetectRequest(BaseModel):
    candidates: List[CandidateInput]

@app.post("/detect-bias")
async def detect_bias_endpoint(request: BiasDetectRequest):
    candidates = [c.dict() for c in request.candidates]
    return detect_bias(candidates)


# ════════════════════════════════════════════════════════════════════════════
# ENDPOINT 4 — Attrition Risk (multi-model, ensemble default)
# ════════════════════════════════════════════════════════════════════════════

@app.post("/predict-attrition")
async def predict_attrition_endpoint(
    file: UploadFile = File(...),
    job_description: str = Form(...),
    model_name: str = Form(default="ensemble")
):
    resume_text, _ = read_resume(file, job_description)
    features     = extract_features_from_resume(resume_text)
    feat_vec     = features_to_model_input(features)
    risk_score   = 0
    risk_factors = []

    if features["job_switches"] >= 5:
        risk_score += 35
        risk_factors.append("⚠️ High job switching (5+ companies)")
    elif features["job_switches"] >= 3:
        risk_score += 15
        risk_factors.append("ℹ️ Moderate job switching (3-4 companies)")

    if features["years_experience"] <= 1 and features["skill_count"] >= 8:
        risk_score += 20
        risk_factors.append("⚠️ Many skills but very low experience")

    if features["leadership_score"] == 0:
        risk_score += 10
        risk_factors.append("ℹ️ No leadership indicators detected")

    if features["project_count"] == 0:
        risk_score += 10
        risk_factors.append("ℹ️ No projects mentioned")

    if features["achievement_count"] >= 3:
        risk_score -= 15
        risk_factors.append("✅ High achievement count — motivated candidate")

    if features["certification_count"] >= 2:
        risk_score -= 10
        risk_factors.append("✅ Multiple certifications — growth-oriented")

    ml_predictions = {}
    selected_model = ALL_MODELS.get(model_name) or best_model

    if scaler is not None:
        feat_array = np.array(feat_vec).reshape(1, -1)
        n_train    = scaler.n_features_in_
        if feat_array.shape[1] < n_train:
            feat_array = np.pad(feat_array, ((0,0),(0, n_train - feat_array.shape[1])))
        else:
            feat_array = feat_array[:, :n_train]
        feat_scaled = scaler.transform(feat_array)

        if selected_model is not None:
            try:
                ml_risk    = round(float(selected_model.predict_proba(feat_scaled)[0][1]) * 100, 1)
                risk_score = round((risk_score + ml_risk) / 2, 1)
                risk_factors.append(f"🤖 {model_name.upper()} attrition probability: {ml_risk}%")
                ml_predictions["selected"] = {"model": model_name, "probability": ml_risk}
            except Exception as e:
                risk_factors.append(f"⚠️ ML model error: {str(e)}")

        # Compare all available models
        for mname, mobj in ALL_MODELS.items():
            if mobj is not None and mobj is not selected_model:
                try:
                    prob = round(float(mobj.predict_proba(feat_scaled)[0][1]) * 100, 1)
                    ml_predictions[mname] = {"model": mname, "probability": prob}
                except Exception:
                    pass

    risk_percentage = max(0, min(100, risk_score))

    if risk_percentage >= 60:
        label, rec = "High Risk",   "🔴 High attrition risk. Review candidate fit carefully."
    elif risk_percentage >= 35:
        label, rec = "Medium Risk", "🟡 Moderate risk. Discuss long-term goals in interview."
    else:
        label, rec = "Low Risk",    "🟢 Low attrition risk. Likely to stay long-term."

    return {
        "attrition_risk":     label,
        "risk_percentage":    risk_percentage,
        "risk_factors":       risk_factors,
        "recommendation":     rec,
        "ml_predictions":     ml_predictions,
        "model_used":         model_name,
        "features_extracted": features,
    }


# ════════════════════════════════════════════════════════════════════════════
# ENDPOINT 5 — Model Results (live CSV from last training run)
# ════════════════════════════════════════════════════════════════════════════

@app.get("/model-results")
async def get_model_results():
    import pandas as pd
    csv_path = os.path.join(os.path.dirname(__file__), "graphs", "model_results.csv")
    if not os.path.exists(csv_path):
        return {
            "available": False,
            "message": "Run 'python -m app.train_model' first."
        }
    df = pd.read_csv(csv_path)
    graphs_dir = os.path.join(os.path.dirname(__file__), "graphs")
    return {
        "available": True,
        "models":     df.to_dict(orient="records"),
        "best_model": df.loc[df["F1 Score"].idxmax(), "Model"],
        "graphs_available": {
            g: os.path.exists(os.path.join(graphs_dir, f"{g}.png"))
            for g in ["model_comparison","confusion_matrix","roc_curve",
                      "feature_importance","pr_curve","calibration_curve","learning_curve"]
        }
    }


# ── Health check ─────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "status":  "✅ Running",
        "transformer": {
            "bert_loaded": SBERT_AVAILABLE,
            "model":       "all-MiniLM-L6-v2 (DistilBERT)" if SBERT_AVAILABLE else "TF-IDF fallback",
        },
        "endpoints": ["/match", "/explain", "/detect-bias",
                      "/predict-attrition", "/model-results"],
        "models_loaded": {k: v is not None for k, v in {
            "best_model": best_model, "scaler": scaler,
            "mlp_model": mlp_model, "ensemble_model": ensemble_model,
            "tuned_rf_model": tuned_rf_model,
        }.items()},
    }