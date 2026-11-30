"""Umbral económico OOF y política tricotómica de zona gris para el modelo final."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common_fase5 import (  # noqa: E402
    FIG_DIR,
    MODELS_DIR,
    SALIDA_DIR,
    bootstrap_ci,
    calibrate_saerens_elkan,
    cost_curve,
    ensure_dirs,
    find_optimal_cost_threshold,
    load_base_data,
    make_feature_config,
    metrics_at_threshold,
    policy_metrics,
    save_json,
)


def main() -> None:
    ensure_dirs()
    print("[threshold] Cargando datos, modelo final y configuración...", flush=True)
    Xtr, ytr, Xva, yva, atr, ava, feats, num, cats = load_base_data()
    with open(SALIDA_DIR / "final_feature_config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    Xa, Xb, features, cat_features, _ = make_feature_config(cfg["name"], Xtr, Xva, cats)
    model = joblib.load(MODELS_DIR / "modelo_final_lgbm.pkl")
    with open(SALIDA_DIR / "best_params.json", encoding="utf-8") as f:
        bp = json.load(f)
    params = dict(bp["best_params"])
    params["n_estimators"] = int(bp["n_estimators_final"])
    params["n_jobs"] = 4
    params["verbose"] = -1
    params["random_state"] = 42

    # OOF sobre train con el modelo final, sin early stopping sobre val
    print("[threshold] Generando predicciones OOF (5-Fold, árboles fijos)...", flush=True)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(Xa), dtype=np.float32)
    fold_ids = np.zeros(len(Xa), dtype=np.int8)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(Xa, ytr), start=1):
        m = lgb.LGBMClassifier(**params)
        m.fit(Xa.iloc[tr_idx], ytr.iloc[tr_idx])
        oof[va_idx] = m.predict_proba(Xa.iloc[va_idx])[:, 1].astype(np.float32)
        fold_ids[va_idx] = fold
        print(f"[threshold] Fold {fold}/5 listo", flush=True)
    np.savez_compressed(
        SALIDA_DIR / "oof_preds_final.npz",
        y_train=ytr.to_numpy(),
        oof_prob=oof,
        fold=fold_ids,
        sk_id_curr=atr["SK_ID_CURR"].to_numpy(),
    )

    y_oof = ytr.to_numpy()
    opt_oof = find_optimal_cost_threshold(y_oof, oof)
    tau = float(opt_oof["optimal_threshold"])
    curve = cost_curve(y_oof, oof)
    curve.to_csv(SALIDA_DIR / "sensibilidad_umbral.csv", index=False)

    # Calibración Saerens-Elkan y umbral económico en PD
    n_pos = int(ytr.sum())
    n_neg = len(ytr) - n_pos
    spw = float(n_neg / n_pos)
    oof_cal = calibrate_saerens_elkan(oof, spw)
    calibrated_curve = cost_curve(y_oof, oof_cal, thresholds=np.round(np.arange(0.01, 0.50, 0.0025), 4))
    idx_cal = int(calibrated_curve["cost_per_applicant_pen"].idxmin())
    tau_pd = float(calibrated_curve.loc[idx_cal, "threshold"])
    tau_pd_theory = 150.0 / (1800.0 + 150.0)

    # Banda de zona gris: 25% alrededor del umbral OOF, con ajuste fino
    rank = float(np.mean(oof < tau))
    half = 0.125
    candidates = []
    for delta in [-0.02, -0.015, -0.01, -0.005, 0.0, 0.005, 0.01, 0.015, 0.02]:
        lq = float(np.clip(rank - half + delta, 0.0, 1.0))
        uq = float(np.clip(rank + half + delta, 0.0, 1.0))
        L = float(np.quantile(oof, lq))
        U = float(np.quantile(oof, uq))
        pm = policy_metrics(y_oof, oof, L, U, manual_alpha=0.5)
        if 0.23 <= pm["grey_rate"] <= 0.27:
            candidates.append(pm)
    if not candidates:
        L = float(np.quantile(oof, max(0.0, rank - half)))
        U = float(np.quantile(oof, min(1.0, rank + half)))
        candidates = [policy_metrics(y_oof, oof, L, U, manual_alpha=0.5)]
    best_policy = sorted(candidates, key=lambda x: x["cost_per_applicant_pen"])[0]
    L = float(best_policy["lower"])
    U = float(best_policy["upper"])

    policy_scenarios = {
        f"alpha_{a}": policy_metrics(y_oof, oof, L, U, manual_alpha=a) for a in [0.0, 0.5, 1.0]
    }
    policy_val = policy_metrics(yva.to_numpy(), model.predict_proba(Xb)[:, 1], L, U, manual_alpha=0.5)

    val_metrics = metrics_at_threshold(yva.to_numpy(), model.predict_proba(Xb)[:, 1], tau)
    approve_all_cost = float(yva.mean() * 1800.0)
    cost_reduction = (approve_all_cost - policy_val["cost_per_applicant_pen"]) / approve_all_cost

    umbral_decision = {
        "model": "modelo_final_lgbm.pkl",
        "cost_matrix": {"fn_pen": 1800.0, "fp_pen": 150.0, "review_pen": 5.0},
        "thresholds": {
            "standard_050": 0.50,
            "optimal_oof_raw": round(tau, 4),
            "optimal_oof_calibrated_pd": round(tau_pd, 4),
            "theoretical_pd": round(tau_pd_theory, 4),
            "calibration_method": "Saerens-Elkan con weight = n_neg / n_pos",
            "calibration_weight": round(spw, 4),
        },
        "oof": {
            "optimal_cost_per_applicant_pen": opt_oof["min_cost_per_applicant"],
            "optimal_total_cost_pen": opt_oof["min_total_cost"],
            "approval_rate_at_optimal": round(float(np.mean(oof < tau)), 4),
            "roc_auc": metrics_at_threshold(y_oof, oof, tau)["roc_auc"],
            "pr_auc": metrics_at_threshold(y_oof, oof, tau)["pr_auc"],
            "ks": metrics_at_threshold(y_oof, oof, tau)["ks"],
        },
        "val_confirmation": {
            "metrics_at_optimal": val_metrics,
            "approve_all_cost_per_applicant_pen": round(approve_all_cost, 4),
        },
    }
    save_json(SALIDA_DIR / "umbral_decision.json", umbral_decision)

    politica_decision = {
        "policy": "tricotomica",
        "lower": round(L, 4),
        "upper": round(U, 4),
        "grey_zone": [round(L, 4), round(U, 4)],
        "rule": "APROBAR_AUTOMATICO si p < L; ZONA_GRIS si L <= p <= U; RECHAZAR_AUTOMATICO si p > U",
        "scores": "score raw del modelo final (weighted), no PD calibrada",
        "oof_policy": best_policy,
        "oof_scenarios": policy_scenarios,
        "val_policy_alpha_0.5": policy_val,
        "val_cost_reduction_vs_approve_all_pct": round(100.0 * cost_reduction, 2),
        "business_targets": {
            "automation_target_pct": 75.0,
            "automation_achieved_pct": round(100.0 * policy_val["automation_rate"], 2),
            "manual_review_volume_per_year": int(round(8000 * policy_val["grey_rate"])),
            "manual_review_cost_per_year_pen": round(8000 * policy_val["grey_rate"] * 5.0, 2),
        },
        "notes": (
            "L/U se eligen sobre OOF con una banda de ~25% de zona gris y costo esperado mínimo. "
            "La revisión manual se modela con alpha=0.5: 50% de corrección del error esperado y costo S/5 por caso. "
            "La confirmación se reporta sobre val."
        ),
    }
    save_json(SALIDA_DIR / "politica_decision.json", politica_decision)

    # Figura F5_02: curva de costo
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ax.plot(curve["threshold"], curve["cost_per_applicant_pen"], color="#1b5e20", lw=2.2, label="Costo esperado OOF")
    ax.axvline(0.50, color="#424242", ls=":", lw=1.6, label="Umbral 0.50")
    ax.axvline(tau, color="#c62828", ls="--", lw=2.0, label=f"Umbral óptimo OOF = {tau:.3f}")
    ax.axvline(tau_pd, color="#1565c0", ls="-.", lw=1.8, label=f"Umbral PD calibrada = {tau_pd:.3f}")
    ax.set_title("Curva de costo esperado vs umbral — Modelo final (OOF train)")
    ax.set_xlabel("Umbral de probabilidad raw")
    ax.set_ylabel("Costo esperado por solicitante (S/)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "F5_02_curva_costo_umbral.png", dpi=300)
    plt.close(fig)

    # Figura F5_03: política de zona gris
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    bins = np.linspace(0, 1, 60)
    ax.hist(oof[y_oof == 0], bins=bins, density=True, alpha=0.50, color="#1565c0", label="Pagadores (TARGET=0)")
    ax.hist(oof[y_oof == 1], bins=bins, density=True, alpha=0.55, color="#c62828", label="Morosos (TARGET=1)")
    ax.axvspan(L, U, color="#fff59d", alpha=0.55, label=f"Zona gris [{L:.3f}, {U:.3f}]")
    ax.axvline(tau, color="#1b5e20", ls="--", lw=2.0, label=f"Umbral costo = {tau:.3f}")
    ax.set_title("Distribución OOF y política tricotómica del modelo final")
    ax.set_xlabel("Score de probabilidad raw")
    ax.set_ylabel("Densidad")
    ax.set_xlim(0, 1)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "F5_03_politica_zona_gris.png", dpi=300)
    plt.close(fig)

    print(
        f"[threshold] tau_raw={tau:.4f} tau_pd={tau_pd:.4f} L={L:.4f} U={U:.4f} "
        f"grey={policy_val['grey_rate']:.4f} automation={policy_val['automation_rate']:.4f} "
        f"cost/app={policy_val['cost_per_applicant_pen']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
