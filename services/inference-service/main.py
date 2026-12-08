"""
Servicio de Inferencia de Riesgo Crediticio — Home Credit (Grupo 12).
Fase 6 CRISP-DM: Implementación Analítica (Consolidación v1.0 sobre FastAPI).

Cumplimiento normativo y gobernanza:
- Ley N.° 29733 (Protección de Datos Personales - Perú): Opera exclusivamente sobre `sk_id_curr`
  (seudonimizado). Rechaza explícitamente campos PII en el payload y no registra datos personales
  en logs.
- Normativa SBS (Equidad y Transparencia): Utiliza el modelo final congelado en Fase 5
  (`modelo_final_lgbm.pkl`, 239 variables autorizadas, excluyendo `CODE_GENDER`,
  `NAME_EDUCATION_TYPE`, `NAME_FAMILY_STATUS` y `NAME_TYPE_SUITE`), aplica la política tricotómica
  definitiva (APROBAR_AUTOMATICO / ZONA_GRIS_REVISION_MANUAL / RECHAZAR_AUTOMATICO), expone la
  Probabilidad de Default calibrada (Saerens-Elkan) y advierte explícitamente su condición de
  prototipo académico.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

# Configuración de logs sin PII (Ley N.° 29733)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | inference-service | %(message)s",
)
logger = logging.getLogger("inference-service")

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR = Path(os.getenv("MODELS_DIR", str(DEFAULT_MODELS_DIR)))
MODEL_FILENAME = os.getenv("MODEL_FILENAME", "modelo_final_lgbm.pkl")
METADATA_FILENAME = os.getenv("METADATA_FILENAME", "metadata_inferencia_final.json")

# Peso de desbalance usado en entrenamiento (N_neg / N_pos) para calibración Saerens-Elkan
SAERENS_ELKAN_WEIGHT = 11.3871

# Campos de identificación directa (PII) estrictamente prohibidos por Ley N.° 29733
FORBIDDEN_PII_KEYS = {
    "dni",
    "nombre",
    "nombres",
    "apellido",
    "apellidos",
    "nombre_completo",
    "full_name",
    "email",
    "correo",
    "telefono",
    "celular",
    "phone",
    "direccion",
    "address",
    "ruc",
    "pasaporte",
}

GOVERNANCE_DISCLAIMER = (
    "Prototipo académico (Fase 6 CRISP-DM). No aprobado para producción real "
    "sin mitigación de sesgos (DIR < 0.80 en educación, edad, región y ocupación) "
    "y revisión legal."
)

_STATE: Dict[str, Any] = {
    "model": None,
    "metadata": None,
    "loaded_at": None,
}


def load_artifacts() -> None:
    """Carga en memoria el modelo final serializado y sus metadatos certificados."""
    model_path = MODELS_DIR / MODEL_FILENAME
    meta_path = MODELS_DIR / METADATA_FILENAME

    if not model_path.exists() or not meta_path.exists():
        logger.warning(
            "Artefactos no encontrados en %s (%s, %s).",
            MODELS_DIR,
            MODEL_FILENAME,
            METADATA_FILENAME,
        )
        return

    _STATE["model"] = joblib.load(model_path)
    with open(meta_path, encoding="utf-8") as f:
        _STATE["metadata"] = json.load(f)
    _STATE["loaded_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    logger.info(
        "Modelo cargado exitosamente: %s | version=%s | n_features=%d",
        MODEL_FILENAME,
        _STATE["metadata"].get("model_version", "unknown"),
        _STATE["metadata"].get("n_features", 0),
    )


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_artifacts()
    yield


app = FastAPI(
    title="Home Credit Risk Scoring — Inference API (Grupo 12)",
    description=(
        "Servicio de inferencia en Python (FastAPI) para estimar el score de incumplimiento "
        "y la Probabilidad de Default calibrada (Saerens-Elkan), aplicar la política tricotómica "
        "de zona gris de Fase 5 y exponer la gobernanza del modelo.\n\n"
        f"**Aviso:** {GOVERNANCE_DISCLAIMER}"
    ),
    version="1.0.0-fase6",
    lifespan=lifespan,
)

# Configuración CORS para consumo desde frontend desplegado (p. ej. Vercel) o local
_raw_origins = os.getenv("ALLOWED_ORIGINS", "*")
_allowed_origins = [o.strip() for o in _raw_origins.split(",") if o.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def calibrate_saerens_elkan(prob_raw: float, weight: float = SAERENS_ELKAN_WEIGHT) -> float:
    """Transformación bayesiana de Saerens-Elkan para restituir la PD real bajo ponderación."""
    p = min(max(float(prob_raw), 1e-7), 1.0 - 1e-7)
    return (p / weight) / (1.0 - p + (p / weight))


class CreditScoringRequest(BaseModel):
    sk_id_curr: int = Field(
        ...,
        gt=0,
        description="Identificador único seudonimizado de la solicitud (Ley N.° 29733).",
        examples=[100002],
    )
    features: Dict[str, Optional[Any]] = Field(
        ...,
        description="Diccionario clave-valor con las variables autorizadas del perfil crediticio.",
    )

    @field_validator("features")
    @classmethod
    def reject_pii_fields(cls, v: Dict[str, Optional[Any]]) -> Dict[str, Optional[Any]]:
        found = [k for k in v.keys() if str(k).strip().lower() in FORBIDDEN_PII_KEYS]
        if found:
            raise ValueError(
                f"Payload rechazado por Ley N.° 29733: no se permiten campos PII ({', '.join(sorted(found))})."
            )
        return v


class BatchCreditScoringRequest(BaseModel):
    applications: List[CreditScoringRequest] = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Lote de solicitudes a calificar (máximo 500 por petición).",
    )


class CreditScoringResponse(BaseModel):
    sk_id_curr: int
    probabilidad_impago: float = Field(
        ..., description="Score raw emitido por LightGBM entrenado con scale_pos_weight."
    )
    probabilidad_default_calibrada: float = Field(
        ..., description="Probabilidad de Default (PD) calibrada mediante Saerens-Elkan."
    )
    decision: str
    requiere_revision_manual: bool
    umbral_optimo_costo: float
    rango_zona_gris: List[float]
    modelo_utilizado: str
    version_modelo: str
    top_factores_modelo: List[Dict[str, Any]]
    latencia_ms: float


def _prepare_dataframe(records: List[Dict[str, Any]], meta: Dict[str, Any]) -> pd.DataFrame:
    """
    Alinea el payload de entrada exactamente a las variables autorizadas del modelo final,
    descartando cualquier atributo protegido (`CODE_GENDER`, `NAME_EDUCATION_TYPE`,
    `NAME_FAMILY_STATUS`, `NAME_TYPE_SUITE`) o campo no autorizado.
    """
    feature_names: List[str] = meta["feature_names"]
    cat_cols: List[str] = meta["categorical_features"]
    cat_domains: Dict[str, List[str]] = meta["categorical_domains"]
    num_cols: List[str] = meta["numerical_features"]

    rows = []
    for rec in records:
        row = {col: rec.get(col, np.nan) for col in feature_names}
        rows.append(row)

    df = pd.DataFrame(rows, columns=feature_names)

    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float32)

    for c in cat_cols:
        vals = df[c].where(df[c].notna(), None)
        vals = [str(v) if v is not None else np.nan for v in vals]
        df[c] = pd.Categorical(vals, categories=cat_domains.get(c, []))

    return df


def _get_thresholds(thr_info: Dict[str, float]) -> tuple[float, float, float]:
    opt = float(thr_info.get("optimal_oof_raw", thr_info.get("optimal_expected_cost", 0.445)))
    low_grey = float(thr_info.get("grey_zone_low", thr_info.get("grey_zone_low_preliminary", 0.3584)))
    high_grey = float(thr_info.get("grey_zone_high", thr_info.get("grey_zone_high_preliminary", 0.5916)))
    return opt, low_grey, high_grey


def _classify_decision(prob: float, thr_info: Dict[str, float]) -> tuple[str, bool]:
    _, low_grey, high_grey = _get_thresholds(thr_info)
    if prob < low_grey:
        return "APROBAR_AUTOMATICO", False
    if prob <= high_grey:
        return "ZONA_GRIS_REVISION_MANUAL", True
    return "RECHAZAR_AUTOMATICO", False


def _top_features(meta: Dict[str, Any], limit: int = 5) -> List[Dict[str, Any]]:
    feats = meta.get("top_15_features_gain") or meta.get("top_10_features_gain") or []
    return feats[:limit]


@app.get("/health", tags=["Operaciones"])
def health_check() -> Dict[str, Any]:
    if _STATE["model"] is None:
        load_artifacts()
    ready = _STATE["model"] is not None and _STATE["metadata"] is not None
    meta = _STATE["metadata"] or {}
    return {
        "status": "ok" if ready else "degraded_model_not_loaded",
        "service": "home-credit-inference-service",
        "phase": "Fase 6 - Implementación Analítica",
        "model_loaded": ready,
        "model_name": MODEL_FILENAME if ready else None,
        "model_version": meta.get("model_version") if ready else None,
        "loaded_at": _STATE["loaded_at"],
        "advertencia_gobernanza": GOVERNANCE_DISCLAIMER,
    }


@app.get("/model/info", tags=["Gobernanza y Metadatos"])
def model_info() -> Dict[str, Any]:
    if _STATE["metadata"] is None:
        load_artifacts()
    if _STATE["metadata"] is None:
        raise HTTPException(status_code=503, detail="Metadatos del modelo no disponibles.")
    meta = _STATE["metadata"]
    return {
        "model_name": meta["model_name"],
        "model_version": meta.get("model_version", "fase5-v1.0"),
        "model_hash_sha256": meta.get("model_hash_sha256"),
        "algorithm": meta["algorithm"],
        "phase": meta["phase"],
        "feature_config": meta.get("feature_config"),
        "n_features": meta["n_features"],
        "n_numerical": len(meta["numerical_features"]),
        "n_categorical": len(meta["categorical_features"]),
        "protected_excluded_features": meta["protected_excluded_features"],
        "governance_notes": meta.get("governance_notes", {}),
        "thresholds": meta["thresholds"],
        "validation_metrics": meta["validation_metrics"],
        "policy_metrics_val": meta.get("policy_metrics_val", {}),
        "fairness_verdict": meta.get("fairness_verdict", {}),
        "top_10_features_gain": _top_features(meta, limit=10),
        "advertencia_gobernanza": GOVERNANCE_DISCLAIMER,
    }


@app.post("/predict", response_model=CreditScoringResponse, tags=["Inferencia"])
def predict_single(req: CreditScoringRequest) -> CreditScoringResponse:
    t0 = time.perf_counter()
    if _STATE["model"] is None or _STATE["metadata"] is None:
        load_artifacts()
    if _STATE["model"] is None or _STATE["metadata"] is None:
        raise HTTPException(status_code=503, detail="Modelo final no cargado en el servidor.")

    meta = _STATE["metadata"]
    model = _STATE["model"]

    df_input = _prepare_dataframe([req.features], meta)
    prob = float(model.predict_proba(df_input)[:, 1][0])
    pd_cal = calibrate_saerens_elkan(prob)

    thr_info = meta["thresholds"]
    opt_thr, low_grey, high_grey = _get_thresholds(thr_info)
    decision, is_grey = _classify_decision(prob, thr_info)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    # Registro seguro sin PII (solo SK_ID_CURR, scores y decisión)
    logger.info(
        "score_request | sk_id_curr=%d | prob_raw=%.4f | pd_cal=%.4f | decision=%s | latency_ms=%.2f",
        req.sk_id_curr,
        prob,
        pd_cal,
        decision,
        latency_ms,
    )

    return CreditScoringResponse(
        sk_id_curr=req.sk_id_curr,
        probabilidad_impago=round(prob, 5),
        probabilidad_default_calibrada=round(pd_cal, 5),
        decision=decision,
        requiere_revision_manual=is_grey,
        umbral_optimo_costo=opt_thr,
        rango_zona_gris=[low_grey, high_grey],
        modelo_utilizado=meta["model_name"],
        version_modelo=meta.get("model_version", "fase5-v1.0"),
        top_factores_modelo=_top_features(meta, limit=5),
        latencia_ms=latency_ms,
    )


@app.post("/predict/batch", tags=["Inferencia"])
def predict_batch(req: BatchCreditScoringRequest) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if _STATE["model"] is None or _STATE["metadata"] is None:
        load_artifacts()
    if _STATE["model"] is None or _STATE["metadata"] is None:
        raise HTTPException(status_code=503, detail="Modelo final no cargado en el servidor.")

    meta = _STATE["metadata"]
    model = _STATE["model"]

    df_input = _prepare_dataframe([item.features for item in req.applications], meta)
    probs = model.predict_proba(df_input)[:, 1]
    thr_info = meta["thresholds"]

    results = []
    for item, p in zip(req.applications, probs):
        prob_val = float(p)
        pd_cal = calibrate_saerens_elkan(prob_val)
        decision, is_grey = _classify_decision(prob_val, thr_info)
        results.append(
            {
                "sk_id_curr": item.sk_id_curr,
                "probabilidad_impago": round(prob_val, 5),
                "probabilidad_default_calibrada": round(pd_cal, 5),
                "decision": decision,
                "requiere_revision_manual": is_grey,
            }
        )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    logger.info("batch_score_request | count=%d | latency_ms=%.2f", len(results), latency_ms)
    return {
        "total_evaluados": len(results),
        "modelo_utilizado": meta["model_name"],
        "version_modelo": meta.get("model_version", "fase5-v1.0"),
        "latencia_total_ms": latency_ms,
        "resultados": results,
    }
