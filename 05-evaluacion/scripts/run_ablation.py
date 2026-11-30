"""Ablación de gobernanza de Fase 5 y selección del conjunto de features del modelo final."""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef, roc_auc_score, average_precision_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common_fase5 import (  # noqa: E402
    FIG_DIR,
    SALIDA_DIR,
    age_group,
    dir_by_group,
    ensure_dirs,
    find_optimal_cost_threshold,
    ks_statistic,
    load_base_data,
    make_feature_config,
    save_json,
)

CONFIGS = [
    "base_240",
    "sin_name_type_suite",
    "sin_occupation",
    "sin_ambas",
    "occupation_agrupada",
    "sin_ambas_region",
    "occupation_agrupada_region",
]


def main() -> None:
    ensure_dirs()
    print("[ablation] Cargando datos...", flush=True)
    Xtr, ytr, Xva, yva, atr, ava, feats, num, cats = load_base_data()
    n_pos = int(ytr.sum())
    n_neg = len(ytr) - n_pos
    spw = round(n_neg / n_pos, 4)
    params = dict(
        objective="binary",
        metric="auc",
        n_estimators=679,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=6,
        min_child_samples=100,
        scale_pos_weight=spw,
        subsample=0.80,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=2.0,
        reg_lambda=5.0,
        cat_smooth=20.0,
        min_data_per_group=100,
        random_state=42,
        n_jobs=4,
        verbose=-1,
    )

    ava = ava.copy()
    ava["AGE_GROUP"] = age_group(ava)
    rows = []
    for name in CONFIGS:
        print(f"[ablation] Entrenando {name}...", flush=True)
        t0 = time.perf_counter()
        Xa, Xb, features, cat_features, config = make_feature_config(name, Xtr, Xva, cats)
        model = lgb.LGBMClassifier(**params)
        model.fit(Xa, ytr)
        prob = model.predict_proba(Xb)[:, 1]
        auc = float(roc_auc_score(yva, prob))
        pr = float(average_precision_score(yva, prob))
        ks = float(ks_statistic(yva.to_numpy(), prob))
        opt = find_optimal_cost_threshold(yva.to_numpy(), prob)
        thr = float(opt["optimal_threshold"])
        cost = float(opt["min_cost_per_applicant"])
        mcc = float(matthews_corrcoef(yva, (prob >= thr).astype(int)))
        approve = prob < thr
        dir_gender = dir_by_group(ava, approve, "CODE_GENDER")["dir"]
        dir_edu = dir_by_group(ava, approve, "NAME_EDUCATION_TYPE")["dir"]
        dir_age = dir_by_group(ava, approve, "AGE_GROUP")["dir"]
        elapsed = time.perf_counter() - t0
        rows.append(
            {
                "escenario": name,
                "n_features": len(features),
                "roc_auc": round(auc, 5),
                "pr_auc": round(pr, 5),
                "ks": round(ks, 5),
                "umbral_optimo": round(thr, 4),
                "costo_por_solicitante_pen": round(cost, 4),
                "mcc": round(mcc, 5),
                "dir_genero": dir_gender,
                "dir_educacion": dir_edu,
                "dir_edad": dir_age,
                "tiempo_seg": round(elapsed, 2),
                "dropped": ",".join(config["dropped"]),
                "added": ",".join(config["added"]),
            }
        )
        print(
            f"[ablation] {name}: AUC={auc:.5f} PR={pr:.5f} KS={ks:.5f} cost={cost:.4f} "
            f"DIR_edu={dir_edu} ({elapsed:.1f}s)",
            flush=True,
        )

    df = pd.DataFrame(rows)
    df.to_csv(SALIDA_DIR / "tablas" / "ablacion_gobernanza_fase5.csv", index=False)

    # Selección: NAME_TYPE_SUITE debe salir; se prefiere occupation_agrupada si mantiene AUC.
    compliant = df[df["escenario"].isin(["sin_name_type_suite", "sin_ambas", "occupation_agrupada"])].copy()
    best_auc = float(compliant["roc_auc"].max())
    near_best = compliant[compliant["roc_auc"] >= best_auc - 0.0010].copy()
    # Preferir ocupación agrupada si está cerca del mejor AUC; luego mayor DIR educativa.
    near_best["preferencia"] = near_best["escenario"].map({"occupation_agrupada": 0, "sin_ambas": 1, "sin_name_type_suite": 2})
    near_best = near_best.sort_values(["preferencia", "dir_educacion"], ascending=[True, False])
    chosen_name = str(near_best.iloc[0]["escenario"])
    Xa, Xb, features, cat_features, config = make_feature_config(chosen_name, Xtr, Xva, cats)
    chosen_row = df[df["escenario"] == chosen_name].iloc[0].to_dict()

    final_config = {
        **config,
        "features": features,
        "categorical_features": cat_features,
        "selection_rationale": (
            "Se elimina NAME_TYPE_SUITE por política de gobernanza. "
            "Se prefiere OCCUPATION_GROUP agrupada si mantiene el AUC dentro de 0.001 del mejor escenario "
            "y mejora la paridad educativa; en caso contrario se excluye OCCUPATION_TYPE."
        ),
        "selection_metrics": chosen_row,
    }
    save_json(SALIDA_DIR / "final_feature_config.json", final_config)
    save_json(
        SALIDA_DIR / "governance_decision.json",
        {
            "chosen_config": chosen_name,
            "chosen_metrics": chosen_row,
            "all_configs": rows,
            "decision": "Modelo final usará el conjunto elegido; se documenta el trade-off AUC/DIR.",
        },
    )
    print(f"[ablation] Configuración elegida: {chosen_name} ({len(features)} features)", flush=True)


if __name__ == "__main__":
    main()
