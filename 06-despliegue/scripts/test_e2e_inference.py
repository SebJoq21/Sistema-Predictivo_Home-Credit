"""
Suite de pruebas extremo a extremo (E2E) y benchmark de latencia con warm-up
para el Servicio de Inferencia FastAPI — Fase 6 CRISP-DM (Home Credit, Grupo 12).
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "services" / "inference-service"))

import main as inference_app  # noqa: E402

OUT_DIR = ROOT_DIR / "06-despliegue" / "salida_fase6"
OUT_DIR.mkdir(parents=True, exist_ok=True)


class LogCaptureHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: List[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(self.format(record))


def _row_to_payload(row: pd.Series, feature_names: List[str]) -> Dict[str, Any]:
    feats: Dict[str, Any] = {}
    for col in feature_names:
        if col in row.index:
            val = row[col]
            if pd.isna(val):
                feats[col] = None
            elif isinstance(val, (np.integer,)):
                feats[col] = int(val)
            elif isinstance(val, (np.floating,)):
                feats[col] = float(val)
            else:
                feats[col] = str(val)
        else:
            feats[col] = None
    return {"sk_id_curr": int(row["SK_ID_CURR"]), "features": feats}


def run_e2e_and_benchmark() -> Dict[str, Any]:
    log_capture = LogCaptureHandler()
    inference_app.logger.addHandler(log_capture)

    val_path = ROOT_DIR / "data" / "processed" / "val.parquet"
    df_val = pd.read_parquet(val_path)

    # Cargar metadatos finales para conocer las 239 features
    meta_path = ROOT_DIR / "models" / "metadata_inferencia_final.json"
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    feature_names: List[str] = meta["feature_names"]

    # Mapear OCCUPATION_TYPE -> OCCUPATION_GROUP si no existe en val.parquet
    if "OCCUPATION_GROUP" not in df_val.columns and "OCCUPATION_TYPE" in df_val.columns:
        occ_map = {
            "Laborers": "OPERATIVO",
            "Drivers": "OPERATIVO",
            "Low-skill Laborers": "OPERATIVO",
            "Cleaning staff": "OPERATIVO",
            "Cooking staff": "OPERATIVO",
            "Waiters/barmen staff": "OPERATIVO",
            "Core staff": "TECNICO_ADMIN",
            "Accountants": "TECNICO_ADMIN",
            "Medicine staff": "TECNICO_ADMIN",
            "High skill tech staff": "TECNICO_ADMIN",
            "Secretaries": "TECNICO_ADMIN",
            "HR staff": "TECNICO_ADMIN",
            "IT staff": "TECNICO_ADMIN",
            "Sales staff": "COMERCIAL",
            "Realty agents": "COMERCIAL",
            "Managers": "DIRECTIVO",
            "Security staff": "SEGURIDAD_SERVICIOS",
            "Private service staff": "SEGURIDAD_SERVICIOS",
        }
        df_val["OCCUPATION_GROUP"] = df_val["OCCUPATION_TYPE"].astype(str).map(occ_map).fillna("OTRO_O_FALTANTE")

    results: Dict[str, Any] = {"tests": {}, "profiles": {}, "benchmark": {}}

    with TestClient(inference_app.app) as client:
        # 1. GET /health
        r_health = client.get("/health")
        assert r_health.status_code == 200, f"/health fallo: {r_health.text}"
        health_json = r_health.json()
        assert health_json["status"] == "ok"
        assert health_json["model_loaded"] is True
        assert health_json["model_name"] == "modelo_final_lgbm.pkl"
        results["tests"]["health_check"] = "PASS"

        # 2. GET /model/info
        r_info = client.get("/model/info")
        assert r_info.status_code == 200
        info_json = r_info.json()
        assert info_json["n_features"] == 239
        assert "CODE_GENDER" in info_json["protected_excluded_features"]
        assert "NAME_TYPE_SUITE" in info_json["protected_excluded_features"]
        assert abs(info_json["thresholds"]["grey_zone_low"] - 0.3584) < 1e-6
        assert abs(info_json["thresholds"]["grey_zone_high"] - 0.5916) < 1e-6
        results["tests"]["model_info"] = "PASS"

        # 3. POST /predict en perfiles reales (Aprobar, Zona Gris, Rechazar)
        sample_df = df_val.head(300)
        found_decisions: Dict[str, Dict[str, Any]] = {}
        for _, row in sample_df.iterrows():
            payload = _row_to_payload(row, feature_names)
            resp = client.post("/predict", json=payload)
            assert resp.status_code == 200
            body = resp.json()
            dec = body["decision"]
            if dec not in found_decisions:
                found_decisions[dec] = {
                    "sk_id_curr": body["sk_id_curr"],
                    "probabilidad_impago": body["probabilidad_impago"],
                    "probabilidad_default_calibrada": body["probabilidad_default_calibrada"],
                    "decision": dec,
                    "requiere_revision_manual": body["requiere_revision_manual"],
                    "latencia_ms": body["latencia_ms"],
                }
            if len(found_decisions) == 3:
                break

        assert len(found_decisions) == 3, f"Solo se encontraron decisiones: {list(found_decisions.keys())}"
        results["profiles"] = found_decisions
        results["tests"]["predict_tricotomico"] = "PASS"

        # 4. Resiliencia ante payload con 100% NaN
        r_nan = client.post("/predict", json={"sk_id_curr": 999999, "features": {}})
        assert r_nan.status_code == 200
        nan_body = r_nan.json()
        assert 0.0 <= nan_body["probabilidad_impago"] <= 1.0
        assert 0.0 <= nan_body["probabilidad_default_calibrada"] <= 1.0
        results["tests"]["predict_resiliencia_nan"] = "PASS"

        # 5. Rechazo de PII (Ley N.° 29733)
        r_pii = client.post(
            "/predict",
            json={"sk_id_curr": 100002, "features": {"dni": "12345678", "nombre": "Juan Perez"}},
        )
        assert r_pii.status_code == 422, f"Esperaba 422 por PII, obtuvo {r_pii.status_code}"
        results["tests"]["rechazo_pii_ley_29733"] = "PASS"

        # 6. POST /predict/batch (50 solicitudes)
        batch_payloads = [_row_to_payload(df_val.iloc[i], feature_names) for i in range(50)]
        r_batch = client.post("/predict/batch", json={"applications": batch_payloads})
        assert r_batch.status_code == 200
        batch_body = r_batch.json()
        assert batch_body["total_evaluados"] == 50
        assert len(batch_body["resultados"]) == 50
        results["tests"]["predict_batch_50"] = "PASS"

        # 7. Verificación de logs sin PII
        all_logs = "\n".join(log_capture.messages).lower()
        for forbidden in ["12345678", "juan perez", "dni=", "nombre="]:
            assert forbidden not in all_logs, f"PII detectado en logs: {forbidden}"
        results["tests"]["auditoria_logs_sin_pii"] = "PASS"

        # 8. Benchmark de latencia con warm-up (10 warm-up + 100 medidas single, 10 medidas batch-50)
        bench_payload = batch_payloads[0]
        for _ in range(10):
            client.post("/predict", json=bench_payload)

        single_times_ms: List[float] = []
        single_server_ms: List[float] = []
        for i in range(100):
            p = batch_payloads[i % 50]
            t0 = time.perf_counter()
            r = client.post("/predict", json=p)
            dt = (time.perf_counter() - t0) * 1000.0
            single_times_ms.append(dt)
            single_server_ms.append(float(r.json()["latencia_ms"]))

        batch_times_ms: List[float] = []
        for _ in range(10):
            t0 = time.perf_counter()
            r = client.post("/predict/batch", json={"applications": batch_payloads})
            dt = (time.perf_counter() - t0) * 1000.0
            batch_times_ms.append(dt)

        results["benchmark"] = {
            "single_predict_n": 100,
            "warmup_calls": 10,
            "single_e2e_ms": {
                "mean": round(float(np.mean(single_times_ms)), 2),
                "p50": round(float(np.percentile(single_times_ms, 50)), 2),
                "p95": round(float(np.percentile(single_times_ms, 95)), 2),
                "p99": round(float(np.percentile(single_times_ms, 99)), 2),
                "min": round(float(np.min(single_times_ms)), 2),
                "max": round(float(np.max(single_times_ms)), 2),
            },
            "single_server_ms": {
                "mean": round(float(np.mean(single_server_ms)), 2),
                "p50": round(float(np.percentile(single_server_ms, 50)), 2),
                "p95": round(float(np.percentile(single_server_ms, 95)), 2),
                "p99": round(float(np.percentile(single_server_ms, 99)), 2),
            },
            "batch_50_e2e_ms": {
                "n_runs": 10,
                "mean": round(float(np.mean(batch_times_ms)), 2),
                "p50": round(float(np.percentile(batch_times_ms, 50)), 2),
                "p95": round(float(np.percentile(batch_times_ms, 95)), 2),
                "ms_per_applicant": round(float(np.mean(batch_times_ms)) / 50.0, 2),
            },
        }

    out_file = OUT_DIR / "e2e_and_benchmark_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(json.dumps(results, indent=2, ensure_ascii=False))
    return results


if __name__ == "__main__":
    run_e2e_and_benchmark()
