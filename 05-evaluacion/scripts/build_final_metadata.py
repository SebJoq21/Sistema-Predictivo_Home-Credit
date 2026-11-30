"""Genera el metadato de inferencia del modelo final para el handoff a Fase 6."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common_fase5 import MODELS_DIR, SALIDA_DIR, load_base_data, make_feature_config  # noqa: E402


def main() -> None:
    Xtr, ytr, Xva, yva, atr, ava, feats, num, cats = load_base_data()
    cfg = json.load(open(SALIDA_DIR / "final_feature_config.json", encoding="utf-8"))
    Xa, Xb, features, cat_features, _ = make_feature_config(cfg["name"], Xtr, Xva, cats)
    model = joblib.load(MODELS_DIR / "modelo_final_lgbm.pkl")
    metrics = json.load(open(SALIDA_DIR / "metricas_evaluacion_final.json", encoding="utf-8"))
    threshold = json.load(open(SALIDA_DIR / "umbral_decision.json", encoding="utf-8"))
    policy = json.load(open(SALIDA_DIR / "politica_decision.json", encoding="utf-8"))
    fairness = json.load(open(SALIDA_DIR / "fairness_summary.json", encoding="utf-8"))

    cat_domains = {c: [str(v) for v in Xa[c].cat.categories.tolist()] for c in cat_features if str(Xa[c].dtype) == "category"}
    num_features = [c for c in features if c not in cat_domains]
    medians = {
        c: (round(float(Xa[c].median()), 6) if not np.isnan(Xa[c].median()) else None)
        for c in num_features
    }
    gain = model.booster_.feature_importance(importance_type="gain")
    total = max(float(np.sum(gain)), 1e-9)
    top = sorted(
        [{"variable": f, "gain_pct": round(100.0 * float(g) / total, 4)} for f, g in zip(features, gain)],
        key=lambda x: x["gain_pct"],
        reverse=True,
    )[:15]

    model_path = MODELS_DIR / "modelo_final_lgbm.pkl"
    sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    meta = {
        "model_name": "modelo_final_lgbm.pkl",
        "model_version": "fase5-v1.0",
        "algorithm": "LightGBM (LGBMClassifier)",
        "phase": "Fase 5 - Evaluación (modelo final)",
        "model_hash_sha256": sha,
        "feature_config": cfg["name"],
        "n_features": len(features),
        "feature_names": features,
        "numerical_features": num_features,
        "categorical_features": list(cat_domains.keys()),
        "categorical_domains": cat_domains,
        "numerical_reference_medians": medians,
        "protected_excluded_features": [
            "CODE_GENDER",
            "NAME_EDUCATION_TYPE",
            "NAME_FAMILY_STATUS",
            "NAME_TYPE_SUITE",
        ],
        "governance_notes": {
            "occupation_type": "reemplazada por OCCUPATION_GROUP (6 macro-grupos)",
            "name_type_suite": "excluida por política de variables sensibles",
            "region_rating_client": "incluida con monitoreo; DIR 0.5621",
            "organization_type": "incluida; proxy de alto riesgo (Cramér's V 0.3208 con género)",
        },
        "thresholds": {
            "standard_050": 0.50,
            "optimal_oof_raw": threshold["thresholds"]["optimal_oof_raw"],
            "optimal_oof_calibrated_pd": threshold["thresholds"]["optimal_oof_calibrated_pd"],
            "theoretical_pd": threshold["thresholds"]["theoretical_pd"],
            "grey_zone_low": policy["lower"],
            "grey_zone_high": policy["upper"],
        },
        "validation_metrics": {
            "roc_auc": metrics["val"]["threshold_optimal_cost"]["roc_auc"],
            "pr_auc": metrics["val"]["threshold_optimal_cost"]["pr_auc"],
            "ks": metrics["val"]["threshold_optimal_cost"]["ks"],
            "mcc": metrics["val"]["threshold_optimal_cost"]["mcc"],
            "cost_per_applicant_pen": metrics["val"]["threshold_optimal_cost"]["cost_per_applicant_pen"],
        },
        "policy_metrics_val": policy["val_policy_alpha_0.5"],
        "fairness_verdict": fairness["verdict"],
        "top_15_features_gain": top,
        "phase6_handoff": True,
    }
    out = MODELS_DIR / "metadata_inferencia_final.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"Metadato final guardado en {out}", flush=True)


if __name__ == "__main__":
    main()
