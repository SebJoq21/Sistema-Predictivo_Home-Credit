"""Explicabilidad SHAP global/local y Top-5 por perfil para el modelo final de Fase 5."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common_fase5 import (  # noqa: E402
    FIG_DIR,
    MODELS_DIR,
    SALIDA_DIR,
    age_group,
    ensure_dirs,
    load_base_data,
    make_feature_config,
    save_json,
)

SAMPLE_N = 5000
TOP_GLOBAL = 15
TOP_PER_PROFILE = 5


def main() -> None:
    ensure_dirs()
    print("[shap] Cargando modelo y datos...", flush=True)
    Xtr, ytr, Xva, yva, atr, ava, feats, num, cats = load_base_data()
    cfg = json.load(open(SALIDA_DIR / "final_feature_config.json", encoding="utf-8"))
    Xa, Xb, features, cat_features, _ = make_feature_config(cfg["name"], Xtr, Xva, cats)
    model = joblib.load(MODELS_DIR / "modelo_final_lgbm.pkl")
    policy = json.load(open(SALIDA_DIR / "politica_decision.json", encoding="utf-8"))
    L, U = float(policy["lower"]), float(policy["upper"])

    rng = np.random.default_rng(42)
    idx_good = np.where(yva.to_numpy() == 0)[0]
    idx_bad = np.where(yva.to_numpy() == 1)[0]
    n_good = int(round(SAMPLE_N * len(idx_good) / len(yva)))
    n_bad = SAMPLE_N - n_good
    sample_idx = np.concatenate(
        [
            rng.choice(idx_good, size=min(n_good, len(idx_good)), replace=False),
            rng.choice(idx_bad, size=min(n_bad, len(idx_bad)), replace=False),
        ]
    )
    sample_idx = np.sort(sample_idx)
    Xs = Xb.iloc[sample_idx].copy()

    print(f"[shap] Calculando TreeSHAP sobre {len(Xs)} solicitudes...", flush=True)
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(Xs, check_additivity=False)
    if isinstance(sv, list):
        sv = sv[1]
    elif np.ndim(sv) == 3:
        sv = sv[:, :, 1]
    sv = np.asarray(sv)
    base = explainer.expected_value
    if isinstance(base, (list, tuple, np.ndarray)):
        base = float(np.ravel(base)[-1])
    base = float(base)

    # Verificación de aditividad
    raw_model = model.predict(Xs, raw_score=True).astype(float)
    raw_shap = base + sv.sum(axis=1)
    max_additivity_error = float(np.max(np.abs(raw_model - raw_shap)))
    print(f"[shap] Error máximo de aditividad: {max_additivity_error:.6f}", flush=True)

    # SHAP summary (beeswarm)
    plt.figure(figsize=(10.5, 7.5))
    shap.summary_plot(sv, Xs, show=False, max_display=TOP_GLOBAL)
    plt.title("SHAP Summary — Modelo final Fase 5 (Top 15 variables)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "F5_07_shap_summary.png", dpi=300, bbox_inches="tight")
    plt.close()

    # SHAP bar
    plt.figure(figsize=(10.0, 6.8))
    shap.summary_plot(sv, Xs, plot_type="bar", show=False, max_display=TOP_GLOBAL)
    plt.title("Importancia media |SHAP| — Modelo final Fase 5 (Top 15)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "F5_08_shap_bar_top15.png", dpi=300, bbox_inches="tight")
    plt.close()

    mean_abs = np.abs(sv).mean(axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:TOP_GLOBAL]
    top_features = [features[i] for i in top_idx]

    cat_feature_set = set(cat_features)
    for rank, i in enumerate(top_idx[:5], start=1):
        feature = features[i]
        plt.figure(figsize=(8.6, 5.0))
        if feature in cat_feature_set:
            cats = Xs[feature].astype(str)
            tmp = pd.DataFrame({"cat": cats, "shap": sv[:, i]})
            agg = tmp.groupby("cat", dropna=False)["shap"].agg(["mean", "count"]).sort_values("count", ascending=False).head(12)
            colors = ["#c62828" if v > 0 else "#1565c0" for v in agg["mean"]]
            labels = [str(x) for x in agg.index]
            plt.barh(labels, agg["mean"], color=colors, alpha=0.80)
            plt.axvline(0, color="#212121", lw=1.0)
            plt.xlabel("SHAP medio (log-odds)")
            plt.title(f"SHAP por categoría — {feature}", fontsize=11, fontweight="bold")
            plt.grid(axis="x", alpha=0.25)
        else:
            shap.dependence_plot(feature, sv, Xs, interaction_index=None, show=False)
            plt.title(f"Dependencia SHAP — {feature}", fontsize=11, fontweight="bold")
        plt.tight_layout()
        plt.savefig(FIG_DIR / f"F5_09_shap_dependence_{rank}_{feature}.png", dpi=300, bbox_inches="tight")
        plt.close()

    # Waterfalls para 3 casos representativos
    prob_val = model.predict_proba(Xb)[:, 1]
    approve_idx = int(np.where(prob_val < L)[0][0])
    grey_candidates = np.where((prob_val >= L) & (prob_val <= U))[0]
    grey_idx = int(grey_candidates[len(grey_candidates) // 2])
    reject_idx = int(np.where(prob_val > U)[0][0])
    for label, pos in [("aprobado", approve_idx), ("zona_gris", grey_idx), ("rechazado", reject_idx)]:
        # localizar el caso en la muestra SHAP; si no está, calcularlo aparte
        if pos in sample_idx:
            local_i = int(np.where(sample_idx == pos)[0][0])
            vals, data_row = sv[local_i], Xs.iloc[local_i]
        else:
            row = Xb.iloc[[pos]]
            v = explainer.shap_values(row, check_additivity=False)
            if isinstance(v, list):
                v = v[1]
            elif np.ndim(v) == 3:
                v = v[:, :, 1]
            vals, data_row = np.asarray(v)[0], row.iloc[0]
        exp = shap.Explanation(
            values=vals,
            base_values=base,
            data=data_row,
            feature_names=features,
        )
        try:
            plt.figure(figsize=(10.0, 5.4))
            shap.plots.waterfall(exp, max_display=12, show=False)
            plt.title(f"SHAP local — caso {label} (score={prob_val[pos]:.4f})", fontsize=11, fontweight="bold")
            plt.tight_layout()
            plt.savefig(FIG_DIR / f"F5_10_shap_waterfall_{label}.png", dpi=300, bbox_inches="tight")
            plt.close()
        except Exception as exc:
            print(f"[shap] Waterfall no disponible para {label}: {exc}. Se usa barra local.", flush=True)
            plt.close("all")
            order = np.argsort(np.abs(vals))[::-1][:12][::-1]
            fig, ax = plt.subplots(figsize=(10.0, 5.4))
            colors = ["#c62828" if vals[j] > 0 else "#1565c0" for j in order]
            ax.barh([features[j] for j in order], vals[order], color=colors, alpha=0.80)
            ax.axvline(0, color="#212121", lw=1.0)
            ax.set_xlabel("Contribución SHAP (log-odds)")
            ax.set_title(f"SHAP local — caso {label} (score={prob_val[pos]:.4f})", fontsize=11, fontweight="bold")
            ax.grid(axis="x", alpha=0.25)
            fig.tight_layout()
            fig.savefig(FIG_DIR / f"F5_10_shap_waterfall_{label}.png", dpi=300, bbox_inches="tight")
            plt.close(fig)

    # Top-5 por perfil operativo
    audit = ava.copy().reset_index(drop=True)
    audit["AGE_GROUP"] = age_group(audit)
    full_scores = prob_val
    profiles = {
        "Aprobación automática": full_scores < L,
        "Zona gris": (full_scores >= L) & (full_scores <= U),
        "Rechazo automático": full_scores > U,
        "Jóvenes (≤30)": audit["EDAD_ANIOS"].to_numpy() <= 30,
        "Thin-file (sin buró)": (Xb["TIENE_BUREAU"].to_numpy() == 0) if "TIENE_BUREAU" in Xb.columns else np.zeros(len(Xb), dtype=bool),
        "Pensionistas": (Xb["NAME_INCOME_TYPE"].astype(str).to_numpy() == "Pensioner") if "NAME_INCOME_TYPE" in Xb.columns else np.zeros(len(Xb), dtype=bool),
    }
    profile_rows = []
    for profile_name, mask in profiles.items():
        mask_sample = mask[sample_idx]
        if int(mask_sample.sum()) < 30:
            continue
        m_abs = np.abs(sv[mask_sample]).mean(axis=0)
        order = np.argsort(m_abs)[::-1][:TOP_PER_PROFILE]
        for rank, i in enumerate(order, start=1):
            profile_rows.append(
                {
                    "perfil": profile_name,
                    "n": int(mask_sample.sum()),
                    "ranking": rank,
                    "variable": features[i],
                    "mean_abs_shap": round(float(m_abs[i]), 6),
                }
            )
    df_profile = pd.DataFrame(profile_rows)
    df_profile.to_csv(SALIDA_DIR / "shap_top5_por_perfil.csv", index=False)

    # Auditoría SHAP de proxies por grupo protegido
    audit["AGE_GROUP"] = age_group(audit)
    group_masks = {
        "GENERO_F": audit["CODE_GENDER"].astype(str).to_numpy() == "F",
        "GENERO_M": audit["CODE_GENDER"].astype(str).to_numpy() == "M",
        "EDU_HIGHER": audit["NAME_EDUCATION_TYPE"].astype(str).to_numpy() == "Higher education",
        "EDU_LOWER_SEC": audit["NAME_EDUCATION_TYPE"].astype(str).to_numpy() == "Lower secondary",
    }
    proxy_rows = []
    for i, feature in enumerate(features):
        row = {
            "variable": feature,
            "mean_abs_shap_global": round(float(mean_abs[i]), 6),
        }
        for gname, gmask in group_masks.items():
            sub = gmask[sample_idx]
            row[f"mean_abs_shap_{gname}"] = round(float(np.abs(sv[sub, i]).mean()), 6) if sub.sum() else None
        proxy_rows.append(row)
    df_proxy = pd.DataFrame(proxy_rows)
    # Diferencia máxima entre grupos (solo columnas de grupo)
    group_cols = [c for c in df_proxy.columns if c.startswith("mean_abs_shap_")]
    df_proxy["max_diff_grupo"] = df_proxy[group_cols].max(axis=1) - df_proxy[group_cols].min(axis=1)
    df_proxy = df_proxy.sort_values("max_diff_grupo", ascending=False)
    df_proxy.to_csv(SALIDA_DIR / "shap_proxy_audit.csv", index=False)

    # Guardar muestra SHAP para trazabilidad
    np.savez_compressed(
        SALIDA_DIR / "shap_values_sample.npz",
        sample_idx=sample_idx,
        shap_values=sv.astype(np.float32),
        base_value=np.array([base], dtype=np.float32),
        feature_names=np.array(features, dtype=object),
    )

    summary = {
        "sample_n": int(len(Xs)),
        "n_features": len(features),
        "base_value": round(base, 6),
        "max_additivity_error": round(max_additivity_error, 8),
        "top_global": [
            {"variable": features[i], "mean_abs_shap": round(float(mean_abs[i]), 6)}
            for i in top_idx
        ],
        "profiles": sorted(profiles.keys()),
        "note": "SHAP en log-odds del modelo final; no usar como probabilidad sin calibrar.",
    }
    save_json(SALIDA_DIR / "shap_summary.json", summary)
    print(df_profile.head(30).to_string(index=False), flush=True)
    print("[shap] Artefactos guardados.", flush=True)


if __name__ == "__main__":
    main()
