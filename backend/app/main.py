"""
AI Root Cause Analyzer - FastAPI Main Application
Provides REST API endpoints for data ingestion, RCA execution,
metrics monitoring, RCA history retrieval, and feedback.
"""
from fastapi import FastAPI, Depends, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator
from typing import List, Optional, Dict, Any, Literal
from sqlalchemy.orm import Session
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import joblib
import json
import time
import math

from app.config import settings
from app.database import get_db, PredictionLog, RCALog, WeightEvolutionLog, Base, engine
from app.engines.integrity_checker import DataIntegrityChecker
from app.engines.drift_detector import DriftDetector
from app.engines.rca_engine import RCAEngine
from app.engines.failure_simulator import FailureSimulator
from app.engines.llm_reasoner import LLMReasoner
from app.engines.vector_memory import VectorMemory
from app.tracer import TracerMiddleware

# ─── FastAPI App ───────────────────────────────────────────

app = FastAPI(
    title="AI Root Cause Analyzer",
    description="Advanced ML Model Monitoring & Root Cause Analysis System",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(TracerMiddleware)

# ─── Engine Initialization ─────────────────────────────────

# Auto-create tables on startup
Base.metadata.create_all(bind=engine)

integrity_checker = DataIntegrityChecker(
    training_stats_path=settings.TRAINING_STATS_PATH
)
drift_detector = DriftDetector(
    training_stats_path=settings.TRAINING_STATS_PATH,
    baseline_data_path=settings.BASELINE_DATA_PATH,
)
rca_engine = RCAEngine()
failure_simulator = FailureSimulator(
    baseline_data_path=settings.BASELINE_DATA_PATH,
    training_stats_path=settings.TRAINING_STATS_PATH,
)
llm_reasoner = LLMReasoner(
    gemini_api_key=settings.GEMINI_API_KEY,
    openai_api_key=settings.OPENAI_API_KEY,
)
vector_memory = VectorMemory(
    api_key=settings.PINECONE_API_KEY,
    index_name=settings.PINECONE_INDEX_NAME,
)

# Load model
model = None
try:
    _model_path = settings.BASELINE_MODEL_PATH
    print(f"[MODEL] Looking for model at: {_model_path}")
    print(f"[MODEL] Path exists: {_model_path.exists()}")
    if _model_path.exists():
        model = joblib.load(_model_path)
        print(f"[MODEL] OK - Loaded successfully: {type(model).__name__}")
    else:
        print(f"[MODEL] WARN - File not found at {_model_path}")
except Exception as e:
    print(f"[MODEL] ERROR - Failed to load: {e}")


# ─── Numpy-safe serialization helper ──────────────────────

def _safe(obj):
    """Recursively convert numpy types to Python native for JSON serialization, handling NaNs."""
    if isinstance(obj, dict):
        return {k: _safe(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_safe(v) for v in obj]
    elif isinstance(obj, (np.bool_,)):
        return bool(obj)
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating, float)):
        return None if math.isnan(obj) else float(obj)
    elif isinstance(obj, np.ndarray):
        return [_safe(v) for v in obj.tolist()]
    return obj


# ─── Pydantic Schemas ─────────────────────────────────────

class FeatureBatch(BaseModel):
    """Bound work and validate the model's exact numeric feature contract."""
    records: List[Dict[str, Optional[float]]] = Field(..., min_length=1, max_length=1000)
    actuals: Optional[List[Literal[0, 1]]] = None

    @model_validator(mode="after")
    def validate_batch(self):
        expected = set(rca_engine.feature_cols)
        for record in self.records:
            if set(record) != expected:
                raise ValueError(f"Each record must contain exactly: {sorted(expected)}")
            if any(value is not None and (isinstance(value, bool) or not math.isfinite(value))
                   for value in record.values()):
                raise ValueError("Features must be finite numbers or null")
        if self.actuals is not None and len(self.actuals) != len(self.records):
            raise ValueError("actuals must have exactly one label per record")
        return self


class IngestRequest(FeatureBatch):
    """Schema for data ingestion endpoint."""
    batch_id: Optional[str] = Field(None, description="Batch identifier")


class IngestResponse(BaseModel):
    status: str
    records_ingested: int
    batch_id: Optional[str]
    anomaly_flags: int


class RCARequest(FeatureBatch):
    """Schema for RCA execution endpoint."""
    mode: Literal["lightweight", "deep"] = "deep"


class FeedbackRequest(BaseModel):
    """Schema for user feedback on RCA results."""
    rca_id: int = Field(..., description="ID of the RCA log entry")
    feedback: Literal["accurate", "rejected"]
    notes: Optional[str] = Field(None, description="Optional correction notes")


class SimulationRequest(BaseModel):
    """Schema for triggering a controlled failure simulation."""
    failure_type: Literal["noise", "drop", "skew", "interaction", "concept", "missing"]
    feature: Optional[str] = Field(None, description="Target feature(s)")
    feature2: Optional[str] = Field(None, description="Second feature for interaction tests")
    n_samples: int = Field(500, ge=10, le=1000)
    noise_factor: float = Field(3.0, ge=0, le=10)
    run_rca: bool = Field(True, description="Automatically run RCA on simulated data")

class FixSimulationRequest(FeatureBatch):
    """Compare model outputs before and after a local feature substitution."""
    fix_type: Literal["impute", "drop"]
    target_feature: str

    @model_validator(mode="after")
    def validate_target(self):
        if self.target_feature not in rca_engine.feature_cols:
            raise ValueError("target_feature must be a model feature")
        return self


# ─── Endpoints ─────────────────────────────────────────────

@app.get("/")
async def root():
    return {
        "service": "AI Root Cause Analyzer",
        "version": "1.0.0",
        "status": "operational",
        "endpoints": ["/ingest", "/rca", "/metrics", "/rca/history", "/feedback", "/simulate", "/simulate/fix", "/benchmark/demo", "/eval/metrics/eval"],
    }


@app.post("/ingest", response_model=IngestResponse)
async def ingest_data(request: IngestRequest, db: Session = Depends(get_db)):
    """
    Ingest prediction data with adaptive anomaly scoring.
    High anomaly scores are flagged for priority RCA processing.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run model training first.")

    df = pd.DataFrame(request.records)
    feature_cols = rca_engine.feature_cols

    # Generate predictions
    X = df[feature_cols].fillna(0)
    predictions = model.predict_proba(X)[:, 1]

    # Adaptive anomaly scoring (higher = more anomalous)
    baseline_rate = rca_engine.training_stats.get("default_rate", 0.3)
    anomaly_scores = np.abs(predictions - baseline_rate)

    anomaly_flags = 0
    for i, record in enumerate(request.records):
        actual = request.actuals[i] if request.actuals is not None else None
        a_score = float(anomaly_scores[i])

        if a_score > 0.3:
            anomaly_flags += 1

        log = PredictionLog(
            input_features=record,
            prediction=float(predictions[i]),
            actual=actual,
            model_version=settings.MODEL_VERSION,
            anomaly_score=a_score,
            batch_id=request.batch_id
        )
        db.add(log)

    db.commit()

    return IngestResponse(
        status="success",
        records_ingested=len(request.records),
        batch_id=request.batch_id,
        anomaly_flags=anomaly_flags,
    )


@app.post("/rca")
async def run_rca(request: RCARequest, db: Session = Depends(get_db)):
    """
    Execute full Root Cause Analysis on a dataset snapshot.
    Supports lightweight and deep modes for cost control.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    df = pd.DataFrame(request.records)
    feature_cols = rca_engine.feature_cols
    X = df[feature_cols].fillna(0)
    predictions = model.predict_proba(X)[:, 1]
    actuals = np.array(request.actuals) if request.actuals is not None else None

    # Step 1: Integrity Check
    integrity_report = integrity_checker.check(df[feature_cols])

    # Step 2: Drift Detection
    drift_report = drift_detector.detect(df[feature_cols], predictions, actuals)

    # Step 3: Vector Memory Search (find similar past cases)
    memory_result = vector_memory.search_similar(rca_result={}, drift_report=drift_report)
    memory_match_score = memory_result.get("match_score", 0.0)

    # Step 4: RCA Analysis (with memory boost)
    rca_result = rca_engine.analyze(
        live_data=df,
        drift_report=drift_report,
        integrity_report=integrity_report,
        predictions=predictions,
        actuals=actuals,
        mode=request.mode,
        memory_match_score=memory_match_score,
    )

    # Step 5: LLM Reasoning (generate explanation & fix)
    llm_output = llm_reasoner.generate_explanation(
        rca_result=rca_result,
        drift_report=drift_report,
        integrity_report=integrity_report,
    )
    rca_result["llm_explanation"] = llm_output

    # Convert numpy types to native Python for JSON serialization
    rca_result = _safe(rca_result)
    integrity_report = _safe(integrity_report)
    drift_report = _safe(drift_report)

    # Store RCA result
    rca_log = RCALog(
        root_cause=rca_result["root_cause"],
        confidence_score=float(rca_result["confidence_score"]),
        severity=rca_result["severity"],
        ranked_features=rca_result["ranked_features"],
        explanation=llm_output.get("explanation", rca_result["root_cause_detail"]),
        suggested_fix=llm_output.get("suggested_fix", ""),
        reasoning_chain=rca_result["reasoning_chain"],
        rca_mode=rca_result["rca_mode"],
        rca_logic_version=rca_result["rca_logic_version"],
        model_version=rca_result["model_version"],
        is_uncertain=bool(rca_result["is_uncertain"]),
    )
    db.add(rca_log)
    db.commit()
    db.refresh(rca_log)

    # Step 6: Store case in vector memory for future pattern matching
    vector_memory.store_case(
        rca_id=rca_log.id,
        rca_result=rca_result,
        drift_report=drift_report,
    )

    return {
        "rca_id": rca_log.id,
        "result": rca_result,
        "integrity_report": integrity_report,
        "drift_report": drift_report,
        "similar_cases": memory_result.get("similar_cases", []),
        "llm_explanation": llm_output,
    }


@app.get("/metrics")
async def get_metrics(window_hours: int = Query(24, ge=1, le=8760), db: Session = Depends(get_db)):
    """
    Get model performance metrics with rolling window tracking.
    """
    cutoff = datetime.utcnow() - timedelta(hours=window_hours)

    logs = db.query(PredictionLog).filter(
        PredictionLog.timestamp >= cutoff,
        PredictionLog.actual.isnot(None)
    ).all()

    if not logs:
        return {
            "window_hours": window_hours,
            "total_predictions": 0,
            "message": "No predictions with ground truth in this window",
        }

    predictions = [log.prediction for log in logs]
    actuals = [log.actual for log in logs]

    from sklearn.metrics import accuracy_score, f1_score
    pred_labels = [1 if p > 0.5 else 0 for p in predictions]

    accuracy = accuracy_score(actuals, pred_labels)
    f1 = f1_score(actuals, pred_labels, zero_division=0)
    avg_anomaly = np.mean([log.anomaly_score for log in logs])

    baseline_acc = rca_engine.training_stats.get("accuracy", 0.85)

    return {
        "window_hours": window_hours,
        "total_predictions": len(logs),
        "accuracy": round(accuracy, 4),
        "f1_score": round(f1, 4),
        "baseline_accuracy": round(baseline_acc, 4),
        "accuracy_drop": round(max(0, baseline_acc - accuracy), 4),
        "avg_anomaly_score": round(avg_anomaly, 4),
        "high_anomaly_count": sum(1 for log in logs if log.anomaly_score > 0.3),
    }


@app.get("/rca/history")
async def get_rca_history(limit: int = Query(20, ge=1, le=100), severity: Optional[str] = None,
                           db: Session = Depends(get_db)):
    """Get historical RCA results with optional severity filtering."""
    query = db.query(RCALog).order_by(RCALog.timestamp.desc())

    if severity:
        query = query.filter(RCALog.severity == severity)

    logs = query.limit(limit).all()

    return {
        "total": len(logs),
        "results": [
            {
                "id": log.id,
                "timestamp": log.timestamp.isoformat() if log.timestamp else None,
                "root_cause": log.root_cause,
                "confidence_score": log.confidence_score,
                "severity": log.severity,
                "is_uncertain": log.is_uncertain,
                "ranked_features": log.ranked_features,
                "explanation": log.explanation,
                "rca_mode": log.rca_mode,
                "user_feedback": log.user_feedback,
            }
            for log in logs
        ],
    }


@app.post("/feedback")
async def submit_feedback(request: FeedbackRequest, db: Session = Depends(get_db)):
    """
    Submit user feedback on an RCA result.
    Active feedback: adjusts diagnostic weights (bounded).
    """
    rca_log = db.query(RCALog).filter(RCALog.id == request.rca_id).first()
    if not rca_log:
        raise HTTPException(status_code=404, detail="RCA record not found")

    rca_log.user_feedback = request.feedback
    rca_log.feedback_notes = request.notes

    weight_update = None
    if request.feedback == "rejected":
        # Active behavioral adjustment: decrease dominant signal weight
        adjustment = {"drift": -0.02, "shap": -0.01}
        weight_update = rca_engine.update_weights(adjustment, reason=f"User rejected RCA #{request.rca_id}")

        evolution = WeightEvolutionLog(
            rca_log_id=request.rca_id,
            previous_weights=weight_update["previous_weights"],
            updated_weights=weight_update["updated_weights"],
            adjustment_reason=weight_update["reason"],
        )
        db.add(evolution)

    db.commit()

    return {
        "status": "feedback_recorded",
        "rca_id": request.rca_id,
        "feedback": request.feedback,
        "weight_update": weight_update,
    }


@app.post("/simulate")
async def run_simulation(request: SimulationRequest, db: Session = Depends(get_db)):
    """
    Run a controlled failure simulation and optionally execute RCA on the result.
    This proves the system can detect injected failures.
    """
    try:
        if request.failure_type == "noise":
            data = failure_simulator.inject_feature_noise(
                feature=request.feature, noise_factor=request.noise_factor,
                n_samples=request.n_samples
            )
        elif request.failure_type == "drop":
            data = failure_simulator.drop_feature(
                feature=request.feature, drop_mode="zero",
                n_samples=request.n_samples
            )
        elif request.failure_type == "skew":
            data = failure_simulator.skew_distribution(
                feature=request.feature, n_samples=request.n_samples
            )
        elif request.failure_type == "interaction":
            data = failure_simulator.inject_interaction_drift(
                feature1=request.feature, feature2=request.feature2,
                n_samples=request.n_samples
            )
        elif request.failure_type == "concept":
            data = failure_simulator.inject_concept_drift(n_samples=request.n_samples)
        elif request.failure_type == "missing":
            features = [request.feature] if request.feature else ["credit_score", "income"]
            data = failure_simulator.inject_missing_values(
                features=features, n_samples=request.n_samples
            )
        else:
            raise HTTPException(status_code=400, detail=f"Unknown failure type: {request.failure_type}")

        result = {
            "simulation_type": request.failure_type,
            "target_feature": request.feature,
            "n_samples": len(data),
            "data_preview": data.head(5).to_dict(orient="records"),
            "dataset_records": data[rca_engine.feature_cols].to_dict(orient="records"),
            "actuals": data["default"].astype(int).tolist() if "default" in data else None,
        }

        # Optionally run RCA on simulated data
        if request.run_rca and model is not None:
            feature_cols = rca_engine.feature_cols
            available_cols = [c for c in feature_cols if c in data.columns]
            X = data[available_cols].fillna(0)
            predictions = model.predict_proba(X)[:, 1]
            actuals = data["default"].values if "default" in data.columns else None

            integrity_report = integrity_checker.check(data[available_cols])
            drift_report = drift_detector.detect(data[available_cols], predictions, actuals)
            rca_result = rca_engine.analyze(
                live_data=data, drift_report=drift_report,
                integrity_report=integrity_report,
                predictions=predictions, actuals=actuals,
                mode="deep",
            )

            result["rca_result"] = rca_result
            result["integrity_report"] = integrity_report
            result["drift_report"] = {
                "drift_detected": drift_report["drift_detected"],
                "drifted_features": drift_report["drifted_features"],
                "overall_drift_severity": drift_report["overall_drift_severity"],
            }

        return _safe(result)

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))




@app.post("/ablation")
async def run_ablation(n_samples: int = Query(500, ge=10, le=1000)):
    """
    Run a comprehensive ablation study across 12 failure scenarios
    and 4 distinct RCA configurations. This evaluates synthetic injections only.
    """
    from app.engines.ablation_runner import AblationRunner
    runner = AblationRunner()
    results = runner.run(n_samples=n_samples)
    return results

@app.get("/eval/metrics/eval")
async def get_evaluation_metrics(db: Session = Depends(get_db)):
    """
    Return reviewed feedback agreement, with unavailable metrics left null.
    """
    logs = db.query(RCALog).all()
    reviewed = [log for log in logs if log.user_feedback in ("accurate", "rejected")]
    buckets = {i: [] for i in range(10)}
    for log in reviewed:
        bucket = min(9, max(0, int(log.confidence_score * 10)))
        buckets[bucket].append(log)
    curve = [
        {"expected_accuracy": round(sum(log.confidence_score for log in items) / len(items), 4),
         "actual_accuracy": round(sum(log.user_feedback == "accurate" for log in items) / len(items), 4),
         "sample_size": len(items)}
        for items in buckets.values() if items
    ]
    return {
        "metrics": {
            "reviewed_agreement_rate": round(sum(log.user_feedback == "accurate" for log in reviewed) / len(reviewed), 4) if reviewed else None,
            "avg_confidence": round(sum(log.confidence_score for log in logs) / len(logs), 4) if logs else None,
            "avg_latency_ms": None,
            "false_positive_rate": None,
            "total_rca_runs": len(logs),
            "reviewed_count": len(reviewed),
        },
        "calibration_curve": curve,
        "scope": "User feedback agreement is not verified diagnostic accuracy. Latency and false-positive rate require labeled measurements.",
    }


@app.post("/simulate/fix")
async def simulate_fix_impact(request: FixSimulationRequest):
    """
    Simulates the impact of applying a specific fix to a failed dataset.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
        
    df = pd.DataFrame(request.records)
    feature_cols = rca_engine.feature_cols
    X = df[feature_cols].fillna(0)
    
    original_preds = model.predict_proba(X)[:, 1]
    modified_df = df.copy()
    if request.fix_type == "impute":
        median_val = rca_engine.training_stats.get("feature_stats", {}).get(request.target_feature, {}).get("median", 0)
        modified_df[request.target_feature] = median_val
    elif request.fix_type == "drop":
        modified_df[request.target_feature] = 0
        
    new_X = modified_df[feature_cols].fillna(0)
    new_preds = model.predict_proba(new_X)[:, 1]
    
    original_labels = original_preds > 0.5
    new_labels = new_preds > 0.5
    result = {
        "fix_category": "Local",
        "fix_applied": f"{request.fix_type.capitalize()} on {request.target_feature}",
        "message": "Model predictions under a feature substitution; no real-world recovery is implied.",
        "prediction_flip_rate": round(float(np.mean(original_labels != new_labels)), 4),
        "before_positive_rate": round(float(np.mean(original_labels)), 4),
        "after_positive_rate": round(float(np.mean(new_labels)), 4),
    }
    if request.actuals is not None:
        from sklearn.metrics import accuracy_score
        result["before_accuracy"] = round(accuracy_score(request.actuals, original_labels), 4)
        result["after_accuracy"] = round(accuracy_score(request.actuals, new_labels), 4)
    return result


@app.post("/benchmark/demo")
async def run_demo_benchmark():
    """
    Instantly runs 5 predefined failure scenarios back-to-back.
    Perfect for 1-click execution in technical interviews or demos.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run model training first.")

    scenarios = [
        {"type": "skew", "feature": "income", "name": "Feature Drift"},
        {"type": "missing", "feature": "credit_score", "name": "Missing Values"},
        {"type": "interaction", "feature": "debt_to_income", "feature2": "loan_amount", "name": "Interaction Failure"},
        {"type": "concept", "name": "Concept Drift"},
        {"type": "noise", "feature": "employment_years", "name": "Noise Injection"}
    ]
    
    results = []
    for s in scenarios:
        n_samples = 200
        if s["type"] == "noise": data = failure_simulator.inject_feature_noise(feature=s["feature"], n_samples=n_samples)
        elif s["type"] == "missing": data = failure_simulator.inject_missing_values(features=[s["feature"]], n_samples=n_samples)
        elif s["type"] == "interaction": data = failure_simulator.inject_interaction_drift(feature1=s["feature"], feature2=s["feature2"], n_samples=n_samples)
        elif s["type"] == "concept": data = failure_simulator.inject_concept_drift(n_samples=n_samples)
        else: data = failure_simulator.skew_distribution(feature=s["feature"], n_samples=n_samples)
        
        feature_cols = rca_engine.feature_cols
        available_cols = [c for c in feature_cols if c in data.columns]
        X = data[available_cols].fillna(0)
        predictions = model.predict_proba(X)[:, 1]
        actuals = data["default"].values if "default" in data.columns else None
        
        integrity_report = integrity_checker.check(data[available_cols])
        drift_report = drift_detector.detect(data[available_cols], predictions, actuals)
        
        t0 = time.perf_counter()
        rca_res = rca_engine.analyze(live_data=data, drift_report=drift_report, integrity_report=integrity_report, predictions=predictions, actuals=actuals, mode="deep")
        latency = round((time.perf_counter() - t0) * 1000, 2)
        
        results.append({
            "scenario": s["name"],
            "root_cause": rca_res["root_cause"],
            "confidence": rca_res["confidence_score"],
            "latency_ms": latency
        })
        
    return _safe({"status": "success", "demo_results": results})


@app.get("/health")
async def health_check():
    return {
        "status": "healthy" if model is not None else "degraded",
        "model_loaded": model is not None,
        "rca_logic_version": settings.RCA_LOGIC_VERSION,
        "model_version": settings.MODEL_VERSION,
        "vector_memory": vector_memory.is_available,
        "llm_provider": "gemini" if settings.GEMINI_API_KEY else ("openai" if settings.OPENAI_API_KEY else "none"),
    }
