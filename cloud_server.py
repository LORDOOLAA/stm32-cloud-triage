"""
Cloud inference server for STM32 triage gateway.
Deploy: Render.com free tier (or Railway, Fly.io).
Loads triage_model_bundle.joblib, serves /classify endpoint.
"""
import json, os, time, logging
from typing import Optional
import numpy as np
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("triage-cloud")
app = FastAPI(title="STM32 Triage Classifier", version="3.0")

BUNDLE_PATH = os.getenv("BUNDLE_PATH", "triage_model_bundle.joblib")
BUNDLE = None
try:
    BUNDLE = joblib.load(BUNDLE_PATH)
    log.info("Loaded bundle: state=%s rhythm=%s" % (BUNDLE['state_classes'], BUNDLE['rhythm_classes']))
except Exception as e:
    log.error("Failed to load bundle: %s" % e)

STANDARD = BUNDLE["standard"] if BUNDLE else {}
QUALITY_GATE = BUNDLE.get("quality_gate", {}) if BUNDLE else {}


class Features(BaseModel):
    hr_bpm:          float = Field(..., ge=0, le=300)
    hr_ppg_bpm:      float = Field(..., ge=0, le=300)
    hr_diff_bpm:     float = Field(..., ge=0, le=200)
    spo2:            float = Field(..., ge=0, le=100)
    qrs_ms:          float = Field(..., ge=0, le=300)
    rr_rmssd_ms:     float = Field(..., ge=0, le=500)
    ppg_quality:     float = Field(..., ge=0, le=1)
    ecg_hf_ratio:    float = Field(..., ge=0, le=1000)
    rr_cv:           float = Field(..., ge=0, le=10)
    rr_deviant_frac: float = Field(..., ge=0, le=1)
    qrs_morph_corr:  float = Field(..., ge=-1, le=1)


class ClassifyRequest(BaseModel):
    device_id: str = Field(..., min_length=1, max_length=64)
    timestamp_ms: int
    features: Features


class ClassifyResponse(BaseModel):
    state: str
    priority: str
    arrhythmia_probability: float
    state_probabilities: dict
    threshold_warnings: list
    inference_ms: float
    server_timestamp_ms: int


def triage_priority(state, hr, spo2, qrs):
    S = STANDARD
    spo2_ok = spo2 is not None and np.isfinite(spo2)
    if (spo2_ok and spo2 < S["spo2_critical"]) or hr > S["hr_severe_high"] or hr < S["hr_severe_low"]:
        return "Emergency_Immediate"
    wide = qrs is not None and np.isfinite(qrs) and qrs >= S["qrs_max_ms"]
    if state != "Normal_Sinus" or wide or (spo2_ok and spo2 < S["spo2_min"]):
        return "Urgent_Review"
    return "Routine_Monitoring"


def forest_vote(model, X):
    X = np.ascontiguousarray(X, dtype=np.float32)
    votes = np.zeros((len(X), len(model.classes_)))
    for est in model.estimators_:
        leaf = est.apply(X)
        votes[np.arange(len(X)), est.tree_.value[leaf, 0, :].argmax(1)] += 1
    return votes / len(model.estimators_)


def classify(features):
    if BUNDLE is None:
        raise HTTPException(503, "Model not loaded on server")

    xs = np.array([[features[k] for k in BUNDLE["features_state"]]], np.float32)
    state_votes = forest_vote(BUNDLE["state"], xs)[0]
    state_classes = BUNDLE["state_classes"]
    state = state_classes[int(state_votes.argmax())]
    state_probs = dict(zip(state_classes, [round(float(p), 3) for p in state_votes]))

    xr = np.array([[features[k] for k in BUNDLE["features_rhythm"]]], np.float32)
    arr_votes = forest_vote(BUNDLE["rhythm"], xr)[0]
    arr_classes = BUNDLE["rhythm_classes"]
    arr_idx = arr_classes.index("Arrhythmia") if "Arrhythmia" in arr_classes else 0
    arr_p = float(arr_votes[arr_idx])

    if arr_p >= 0.5 and state == "Normal_Sinus":
        state = "Arrhythmia"

    if features["hr_bpm"] < STANDARD["hr_min"] and state == "Normal_Sinus":
        state = "Bradycardia_ECG_only"

    warnings = []
    if features["spo2"] < STANDARD["spo2_critical"]:
        warnings.append("Critical SpO2 (%.1f%%)" % features['spo2'])
    elif features["spo2"] < STANDARD["spo2_min"]:
        warnings.append("Low SpO2 (%.1f%%)" % features['spo2'])
    if features["ppg_quality"] < QUALITY_GATE.get("ppg_quality_min", 0.3):
        warnings.append("Low PPG quality (%.2f)" % features['ppg_quality'])
        if state == "Normal_Sinus":
            state = "Low_Quality_Recheck"

    priority = triage_priority(state, features["hr_bpm"], features["spo2"], features["qrs_ms"])

    return {
        "state": state,
        "priority": priority,
        "arrhythmia_probability": round(arr_p, 3),
        "state_probabilities": state_probs,
        "threshold_warnings": warnings,
    }


@app.get("/")
def root():
    return {"service": "STM32 Triage Classifier", "version": "3.0", "status": "ok"}


@app.get("/health")
def health():
    return {"status": "ok" if BUNDLE is not None else "no_model",
            "model_loaded": BUNDLE is not None,
            "server_time_ms": int(time.time() * 1000)}


@app.get("/model_info")
def model_info():
    if BUNDLE is None:
        raise HTTPException(503, "Model not loaded")
    return {
        "state_classes": BUNDLE["state_classes"],
        "rhythm_classes": BUNDLE["rhythm_classes"],
        "features_state": BUNDLE["features_state"],
        "features_rhythm": BUNDLE["features_rhythm"],
        "bundle_version": BUNDLE.get("bundle_version", "unknown"),
        "quality_gate": QUALITY_GATE,
    }


@app.post("/classify", response_model=ClassifyResponse)
def classify_endpoint(req: ClassifyRequest):
    t0 = time.perf_counter()
    try:
        result = classify(req.features.model_dump())
    except HTTPException:
        raise
    except Exception as e:
        log.exception("Classification failed")
        raise HTTPException(500, "Classification error: %s" % e)
    result["inference_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    result["server_timestamp_ms"] = int(time.time() * 1000)
    log.info("device=%s state=%s pri=%s arr_p=%s inference=%sms" % (
        req.device_id, result['state'], result['priority'],
        result['arrhythmia_probability'], result['inference_ms']))
    return result
