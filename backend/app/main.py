"""
AI Root Cause Analyzer - FastAPI Main Application
Provides REST API endpoints for data ingestion, RCA execution,
metrics monitoring, RCA history retrieval, and feedback.
"""
from collections import deque
from fastapi import FastAPI, Depends, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ConfigDict, BaseModel, Field, model_validator
from typing import List, Optional, Dict, Any, Literal
from sqlalchemy import case, func
from sqlalchemy.orm import Session
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from app.guard import RequestGuard
from app.ops.routes import router as ops_router
from app.ops.tasks import worker
from app.ops import tasks
from app.recovery import StorageUnavailable
from app.database import snapshots
from contextlib import asynccontextmanager, suppress
import asyncio

@asynccontextmanager
async def lifespan(_app):
    task = asyncio.create_task(worker())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
import time
import math
import os

from app.config import settings
from app.database import get_db, PredictionLog, RCALog, Base, engine
from app.engines.integrity_checker import DataIntegrityChecker
from app.engines.drift_detector import DriftDetector
from app.engines.rca_engine import RCAEngine
from app.engines.failure_simulator import FailureSimulator
from app.engines.llm_reasoner import LLMReasoner
from app.engines.vector_memory import VectorMemory
from app.tracer import TracerMiddleware

# ─── FastAPI App ───────────────────────────────────────────

app = FastAPI(
    lifespan=lifespan,
    title="AI Root Cause Analyzer",
    description="Advanced ML Model Monitoring & Root Cause Analysis System",
    version="1.0.0",
)

# Diagnostic only. Never persist request headers or use a claimed identity for access.
app.state.uptime_probes = deque(maxlen=384)
app.include_router(ops_router)
app.add_middleware(RequestGuard)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(TracerMiddleware)


@app.exception_handler(RequestValidationError)
async def validation_error(_request, exc):
    # Never echo the entire batch or attempt to serialize nonfinite inputs.
    return JSONResponse(status_code=422, content={"detail": [
        {"loc": e["loc"], "msg": e["msg"]} for e in exc.errors()[:5]
    ]})

# ─── Engine Initialization ─────────────────────────────────

# Auto-create tables on startup
if os.getenv("RCA_HOSTED_PG") == "1":
    snapshots.initialize(engine, Base.metadata, os.getenv("RCA_VAULT_KEY") or settings.API_KEY,
                         os.getenv("RCA_REQUIRE_RESTORE") == "1")
Base.metadata.create_all(bind=engine)
if snapshots and not snapshots.restored:
    snapshots.save()


@app.exception_handler(StorageUnavailable)
async def recovery_error(_request, _exc):
    return JSONResponse(status_code=503, headers={"Retry-After": "30"},
                        content={"detail": "Snapshot unavailable. Retry with the same delivery ID."})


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

model = rca_engine.model
if model is not None and drift_detector.baseline_data is not None:
    reference = drift_detector.baseline_data[rca_engine.feature_cols].fillna(0)
    drift_detector.reference_rate = float(model.predict_proba(reference)[:, 1].mean())


def lab_ready():
    return (model is not None and bool(rca_engine.feature_cols)
            and drift_detector.reference_rate is not None)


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
        return None if not math.isfinite(obj) else float(obj)
    elif isinstance(obj, np.ndarray):
        return [_safe(v) for v in obj.tolist()]
    return obj


# ─── Pydantic Schemas ─────────────────────────────────────

class FeatureBatch(BaseModel):
    """Bound work and validate the model's exact numeric feature contract."""
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    records: List[Dict[str, Optional[float]]] = Field(..., min_length=1, max_length=1000)
    actuals: Optional[List[int]] = Field(None, max_length=1000)

    @model_validator(mode="after")
    def validate_batch(self):
        expected = set(rca_engine.feature_cols)
        for record in self.records:
            if set(record) != expected:
                raise ValueError(f"Each record must contain exactly: {sorted(expected)}")
            if any(value is not None and (isinstance(value, bool) or abs(value) > 1e30)
                   for value in record.values()):
                raise ValueError("Features must be numbers between -1e30 and 1e30 or null")
        if self.actuals is not None and not set(self.actuals) <= {0, 1}:
            raise ValueError("Labels must be 0 or 1")
        if self.actuals is not None and len(self.actuals) != len(self.records):
            raise ValueError("actuals must have exactly one label per record")
        return self


class IngestRequest(FeatureBatch):
    """Schema for data ingestion endpoint."""
    batch_id: Optional[str] = Field(None, max_length=100, description="Batch identifier")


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
    notes: Optional[str] = Field(None, max_length=2000, description="Optional correction notes")


class SimulationRequest(BaseModel):
    """Schema for triggering a controlled failure simulation."""
    failure_type: Literal["noise", "drop", "skew", "interaction", "concept", "missing"]
    feature: Optional[str] = Field(None, description="Target feature(s)")
    feature2: Optional[str] = Field(None, description="Second feature for interaction tests")
    n_samples: int = Field(500, ge=10, le=1000)
    noise_factor: float = Field(3.0, ge=0, le=10)
    run_rca: bool = Field(True, description="Automatically run RCA on simulated data")

    @model_validator(mode="after")
    def validate_features(self):
        for name in (self.feature, self.feature2):
            if name is not None and name not in rca_engine.feature_cols:
                raise ValueError("Unknown feature")
        if self.failure_type not in ("concept", "missing") and not self.feature:
            raise ValueError("Choose a feature")
        if self.failure_type == "interaction" and (not self.feature2 or self.feature2 == self.feature):
            raise ValueError("Choose two different features")
        return self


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
def root():
    return {
        "service": "AI Root Cause Analyzer",
        "version": "1.0.0",
        "status": "operational",
        "endpoints": ["/ingest", "/rca", "/metrics", "/rca/history", "/feedback", "/simulate", "/simulate/fix", "/benchmark/demo", "/eval/metrics/eval"],
    }


@app.post("/ingest", response_model=IngestResponse)
def ingest_data(request: IngestRequest, db: Session = Depends(get_db)):
    """
    Ingest prediction data with adaptive anomaly scoring.
    High anomaly scores are flagged for priority RCA processing.
    """
    if not lab_ready():
        raise HTTPException(status_code=503, detail="Model not loaded. Run model training first.")

    df = pd.DataFrame(request.records, dtype=float)
    feature_cols = rca_engine.feature_cols

    # Generate predictions
    X = df[feature_cols].fillna(0)
    predictions = model.predict_proba(X)[:, 1]

    # Adaptive anomaly scoring (higher = more anomalous)
    baseline_rate = rca_engine.training_stats.get("default_rate", 0.3)
    anomaly_scores = np.abs(predictions - baseline_rate)

    anomaly_flags = 0
    for i in range(len(request.records)):
        actual = request.actuals[i] if request.actuals is not None else None
        a_score = float(anomaly_scores[i])

        if a_score > 0.3:
            anomaly_flags += 1

        log = PredictionLog(
            input_features={},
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
def run_rca(request: RCARequest, db: Session = Depends(get_db)):
    """
    Execute full Root Cause Analysis on a dataset snapshot.
    Supports lightweight and deep modes for cost control.
    """
    if not lab_ready():
        raise HTTPException(status_code=503, detail="Model not loaded.")

    df = pd.DataFrame(request.records, dtype=float)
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
def get_metrics(window_hours: int = Query(24, ge=1, le=720), db: Session = Depends(get_db)):
    """
    Get model performance metrics with rolling window tracking.
    """
    cutoff = datetime.now(timezone.utc) - timedelta(hours=window_hours)

    positive = PredictionLog.prediction > 0.5
    actual = PredictionLog.actual == 1
    total, tp, fp, fn, avg_anomaly, high = db.query(
        func.count(PredictionLog.id),
        func.sum(case((positive & actual, 1), else_=0)),
        func.sum(case((positive & ~actual, 1), else_=0)),
        func.sum(case((~positive & actual, 1), else_=0)),
        func.avg(PredictionLog.anomaly_score),
        func.sum(case((PredictionLog.anomaly_score > 0.3, 1), else_=0)),
    ).filter(PredictionLog.timestamp >= cutoff, PredictionLog.actual.isnot(None)).one()

    if not total:
        return {
            "window_hours": window_hours,
            "total_predictions": 0,
            "message": "No predictions with ground truth in this window",
        }
    accuracy = (total - fp - fn) / total
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    baseline_acc = rca_engine.training_stats.get("accuracy", 0.85)

    return {
        "window_hours": window_hours,
        "total_predictions": total,
        "accuracy": round(accuracy, 4),
        "f1_score": round(f1, 4),
        "baseline_accuracy": round(baseline_acc, 4),
        "accuracy_drop": round(max(0, baseline_acc - accuracy), 4),
        "avg_anomaly_score": round(avg_anomaly, 4),
        "high_anomaly_count": high,
    }


@app.get("/rca/history")
def get_rca_history(limit: int = Query(20, ge=1, le=100), severity: Optional[Literal["low", "medium", "high"]] = None,
                           db: Session = Depends(get_db)):
    """Get historical RCA results with optional severity filtering."""
    query = db.query(RCALog).order_by(RCALog.timestamp.desc(), RCALog.id.desc())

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
def submit_feedback(request: FeedbackRequest, db: Session = Depends(get_db)):
    """
    Submit user feedback on an RCA result.
    Reviews are kept separate from the scoring policy.
    """
    rca_log = db.query(RCALog).filter(RCALog.id == request.rca_id).first()
    if not rca_log:
        raise HTTPException(status_code=404, detail="RCA record not found")

    rca_log.user_feedback = request.feedback
    rca_log.feedback_notes = request.notes

    # Record reviews for offline evaluation. A vote must never silently
    # change the scoring policy of a single server process.
    db.commit()

    return {
        "status": "feedback_recorded",
        "rca_id": request.rca_id,
        "feedback": request.feedback,
        "weight_update": None,
    }


@app.post("/simulate")
def run_simulation(request: SimulationRequest, db: Session = Depends(get_db)):
    """
    Run a controlled failure simulation and optionally execute RCA on the result.
    This proves the system can detect injected failures.
    """
    if request.run_rca and not lab_ready():
        raise HTTPException(status_code=503, detail="Model not loaded.")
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
def run_ablation(n_samples: int = Query(500, ge=10, le=1000)):
    """
    Run a comprehensive ablation study across 12 failure scenarios
    and 4 distinct RCA configurations. This evaluates synthetic injections only.
    """
    if not lab_ready():
        raise HTTPException(status_code=503, detail="Model not loaded.")
    from app.engines.ablation_runner import AblationRunner
    runner = AblationRunner()
    results = runner.run(n_samples=n_samples)
    return results

@app.get("/eval/metrics/eval")
def get_evaluation_metrics(db: Session = Depends(get_db)):
    """
    Return reviewed feedback agreement, with unavailable metrics left null.
    """
    total, avg_score = db.query(func.count(RCALog.id), func.avg(RCALog.confidence_score)).one()
    bucket = case(*[(RCALog.confidence_score < i / 10, i - 1) for i in range(1, 10)], else_=9)
    groups = db.query(
        bucket, func.count(RCALog.id), func.avg(RCALog.confidence_score),
        func.sum(case((RCALog.user_feedback == "accurate", 1), else_=0)),
    ).filter(RCALog.user_feedback.in_(("accurate", "rejected"))).group_by(bucket).order_by(bucket).all()
    reviewed = sum(n for _, n, _, _ in groups)
    agreed = sum(hits for _, _, _, hits in groups)
    curve = [
        {"expected_accuracy": round(score, 4), "actual_accuracy": round(hits / n, 4), "sample_size": n}
        for _, n, score, hits in groups
    ]
    return {
        "metrics": {
            "reviewed_agreement_rate": round(agreed / reviewed, 4) if reviewed else None,
            "avg_confidence": round(avg_score, 4) if total else None,
            "avg_latency_ms": None,
            "false_positive_rate": None,
            "total_rca_runs": total,
            "reviewed_count": reviewed,
        },
        "calibration_curve": curve,
        "scope": "User feedback agreement is not verified diagnostic accuracy. Latency and false-positive rate require labeled measurements.",
    }


@app.post("/simulate/fix")
def simulate_fix_impact(request: FixSimulationRequest):
    """
    Simulates the impact of applying a specific fix to a failed dataset.
    """
    if not lab_ready():
        raise HTTPException(status_code=503, detail="Model not loaded.")
        
    df = pd.DataFrame(request.records, dtype=float)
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
def run_demo_benchmark():
    """
    Instantly runs 5 predefined failure scenarios back-to-back.
    Perfect for 1-click execution in technical interviews or demos.
    """
    if not lab_ready():
        raise HTTPException(status_code=503, detail="Model not loaded.")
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


@app.head("/health", include_in_schema=False)
@app.get("/health")
def health_check(request: Request, response: Response, history: bool = False):
    worker_ok = tasks.heartbeat is not None and time.monotonic() - tasks.heartbeat < 120
    durable = bool(snapshots and not snapshots.failed and snapshots.last_verified
                   and time.time() - snapshots.last_verified < 300)
    # A successful worker cycle includes a query against the workspace task table.
    postgres = engine.dialect.name == "postgresql"
    ready = (lab_ready() and (not snapshots or durable)
             and (not (postgres or snapshots) or worker_ok))
    response.headers["Cache-Control"] = "no-store"
    response.status_code = 200 if ready else 503
    if "uptimerobot" in request.headers.get("user-agent", "")[:512].lower():
        request.app.state.uptime_probes.append({
            "at": int(time.time()), "method": request.method, "status": response.status_code
        })
    summary = {}
    if history:
        start = int(time.time()) - 86400
        hours = [dict(start=start + n*3600, count=0, failed=0) for n in range(24)]
        for probe in list(request.app.state.uptime_probes):
            if probe["at"] >= start:
                slot = hours[min(23, (probe["at"] - start) // 3600)]
                slot["count"] += 1
                slot["failed"] += int(probe["status"] != 200)
        summary["hours"] = hours
    return {
        **summary,
        "status": "healthy" if ready else "degraded",
        "worker_alive": worker_ok,
        "database": engine.dialect.name,
        "release": os.getenv("RCA_DEPLOY_REF", "local"),
        "storage": ("verified" if durable else "unavailable") if snapshots else
                   (("postgres" if worker_ok else "unavailable") if postgres else "local"),
        "model_loaded": model is not None,
        "auth_required": bool(settings.API_KEY),
        "rca_logic_version": settings.RCA_LOGIC_VERSION,
        "model_version": settings.MODEL_VERSION,
        "vector_memory": vector_memory.is_available,
        "llm_provider": "gemini" if settings.GEMINI_API_KEY else ("openai" if settings.OPENAI_API_KEY else "none"),
    }
