"""Optimización de hiperparámetros y entrenamiento del modelo final de Fase 5."""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import matthews_corrcoef, roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common_fase5 import (  # noqa: E402
    MODELS_DIR,
    SALIDA_DIR,
    ensure_dirs,
    find_optimal_cost_threshold,
    ks_statistic,
    load_base_data,
    make_feature_config,
    metrics_at_threshold,
    save_json,
)

N_TRIALS = 8
N_SPLITS_SEARCH = 3
N_SPLITS_FINAL = 5
TIMEOUT_SEC = 1500


def main() -> None:
    ensure_dirs()
    print("[optimization] Cargando datos y configuración elegida...", flush=True)
    Xtr, ytr, Xva, yva, atr, ava, feats, num, cats = load_base_data()
    with open(SALIDA_DIR / "final_feature_config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    chosen = cfg["name"]
    Xa, Xb, features, cat_features, config = make_feature_config(chosen, Xtr, Xva, cats)
    print(f"[optimization] Configuración: {chosen} ({len(features)} features)", flush=True)

    n_pos = int(ytr.sum())
    n_neg = len(ytr) - n_pos
    spw = round(n_neg / n_pos, 4)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "binary",
            "metric": "auc",
            "n_estimators": 700,
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.08, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "max_depth": trial.suggest_int("max_depth", 4, 8),
            "min_child_samples": trial.suggest_int("min_child_samples", 50, 250),
            "subsample": trial.suggest_float("subsample", 0.60, 0.95),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.60, 0.95),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 8.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 15.0),
            "min_data_per_group": trial.suggest_int("min_data_per_group", 50, 250),
            "cat_smooth": trial.suggest_float("cat_smooth", 10.0, 40.0),
            "scale_pos_weight": spw,
            "random_state": 42,
            "n_jobs": 4,
            "verbose": -1,
        }
        skf = StratifiedKFold(n_splits=N_SPLITS_SEARCH, shuffle=True, random_state=42)
        aucs, prs = [], []
        for fold, (tr_idx, va_idx) in enumerate(skf.split(Xa, ytr), start=1):
            model = lgb.LGBMClassifier(**params)
            model.fit(
                Xa.iloc[tr_idx],
                ytr.iloc[tr_idx],
                eval_set=[(Xa.iloc[va_idx], ytr.iloc[va_idx])],
                eval_metric="auc",
                callbacks=[lgb.early_stopping(30, first_metric_only=True, verbose=False)],
            )
            prob = model.predict_proba(Xa.iloc[va_idx])[:, 1]
            aucs.append(float(roc_auc_score(ytr.iloc[va_idx], prob)))
            prs.append(float(average_precision_score(ytr.iloc[va_idx], prob)))
            trial.set_user_attr(f"best_iter_fold_{fold}", int(model.best_iteration_ or params["n_estimators"]))
        trial.set_user_attr("mean_pr_auc", float(np.mean(prs)))
        trial.set_user_attr("mean_auc", float(np.mean(aucs)))
        return float(np.mean(aucs))

    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    print(f"[optimization] Optuna: {N_TRIALS} trials x {N_SPLITS_SEARCH} folds (timeout {TIMEOUT_SEC}s)...", flush=True)
    t0 = time.perf_counter()
    study.optimize(objective, n_trials=N_TRIALS, timeout=TIMEOUT_SEC, show_progress_bar=False)
    search_time = time.perf_counter() - t0
    print(f"[optimization] Búsqueda completada en {search_time:.1f}s | best AUC={study.best_value:.5f}", flush=True)

    trials_rows = []
    for t in study.trials:
        row = {
            "number": t.number,
            "state": str(t.state),
            "value_roc_auc": t.value,
            "mean_pr_auc": t.user_attrs.get("mean_pr_auc"),
            "params": json.dumps(t.params, ensure_ascii=False),
        }
        trials_rows.append(row)
    pd.DataFrame(trials_rows).to_csv(SALIDA_DIR / "optuna_trials.csv", index=False)

    best_params = dict(study.best_params)
    best_params.update(
        {
            "objective": "binary",
            "metric": "auc",
            "subsample_freq": 1,
            "scale_pos_weight": spw,
            "random_state": 42,
            "n_jobs": 4,
            "verbose": -1,
        }
    )

    # CV final de 5 folds con los mejores hiperparámetros
    print("[optimization] Validación cruzada final de 5 folds...", flush=True)
    skf = StratifiedKFold(n_splits=N_SPLITS_FINAL, shuffle=True, random_state=42)
    cv_rows = []
    for fold, (tr_idx, va_idx) in enumerate(skf.split(Xa, ytr), start=1):
        params_fold = dict(best_params)
        params_fold["n_estimators"] = 1200
        model = lgb.LGBMClassifier(**params_fold)
        model.fit(
            Xa.iloc[tr_idx],
            ytr.iloc[tr_idx],
            eval_set=[(Xa.iloc[va_idx], ytr.iloc[va_idx])],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False)],
        )
        prob = model.predict_proba(Xa.iloc[va_idx])[:, 1]
        y_fold = ytr.iloc[va_idx].to_numpy()
        opt = find_optimal_cost_threshold(y_fold, prob)
        cv_rows.append(
            {
                "fold": fold,
                "n_train": len(tr_idx),
                "n_val": len(va_idx),
                "roc_auc": round(float(roc_auc_score(y_fold, prob)), 5),
                "pr_auc": round(float(average_precision_score(y_fold, prob)), 5),
                "ks": round(float(ks_statistic(y_fold, prob)), 5),
                "best_iteration": int(model.best_iteration_ or 1200),
                "umbral_optimo": opt["optimal_threshold"],
                "costo_por_solicitante_pen": opt["min_cost_per_applicant"],
                "mcc_opt": round(float(matthews_corrcoef(y_fold, (prob >= opt["optimal_threshold"]).astype(int))), 5),
            }
        )
        print(
            f"[optimization] Fold {fold}: AUC={cv_rows[-1]['roc_auc']:.5f} PR={cv_rows[-1]['pr_auc']:.5f} "
            f"best_iter={cv_rows[-1]['best_iteration']}",
            flush=True,
        )
    df_cv = pd.DataFrame(cv_rows)
    df_cv.to_csv(SALIDA_DIR / "cv_final.csv", index=False)

    mean_best_iter = int(np.mean(df_cv["best_iteration"]))
    n_estimators_final = max(100, int(round(mean_best_iter * 1.05)))
    final_params = dict(best_params)
    final_params["n_estimators"] = n_estimators_final
    print(f"[optimization] Refit final con {n_estimators_final} árboles (sin early stopping sobre val)...", flush=True)
    final_model = lgb.LGBMClassifier(**final_params)
    final_model.fit(Xa, ytr)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "modelo_final_lgbm.pkl"
    joblib.dump(final_model, model_path)

    prob_val = final_model.predict_proba(Xb)[:, 1]
    opt_val = find_optimal_cost_threshold(yva.to_numpy(), prob_val)
    val_metrics = metrics_at_threshold(yva.to_numpy(), prob_val, 0.50)
    val_metrics_opt = metrics_at_threshold(yva.to_numpy(), prob_val, opt_val["optimal_threshold"])

    summary = {
        "model_name": "modelo_final_lgbm.pkl",
        "algorithm": "LightGBM (LGBMClassifier)",
        "phase": "Fase 5 - Evaluación (modelo final)",
        "feature_config": chosen,
        "n_features": len(features),
        "features": features,
        "categorical_features": cat_features,
        "best_params": best_params,
        "n_estimators_final": n_estimators_final,
        "search_time_sec": round(search_time, 1),
        "n_trials": len(study.trials),
        "cv_final": {
            "folds": cv_rows,
            "roc_auc_mean": round(float(df_cv["roc_auc"].mean()), 5),
            "roc_auc_std": round(float(df_cv["roc_auc"].std(ddof=1)), 5),
            "pr_auc_mean": round(float(df_cv["pr_auc"].mean()), 5),
            "pr_auc_std": round(float(df_cv["pr_auc"].std(ddof=1)), 5),
            "ks_mean": round(float(df_cv["ks"].mean()), 5),
            "ks_std": round(float(df_cv["ks"].std(ddof=1)), 5),
            "best_iteration_mean": mean_best_iter,
            "costo_optimo_medio": round(float(df_cv["costo_por_solicitante_pen"].mean()), 4),
        },
        "val": {
            "threshold_050": val_metrics,
            "threshold_optimal_cost": val_metrics_opt,
            "optimal_threshold": opt_val["optimal_threshold"],
            "optimal_cost_per_applicant_pen": opt_val["min_cost_per_applicant"],
        },
    }
    save_json(SALIDA_DIR / "metricas_evaluacion_final.json", summary)
    save_json(
        SALIDA_DIR / "best_params.json",
        {
            "model": "modelo_final_lgbm.pkl",
            "feature_config": chosen,
            "n_features": len(features),
            "best_params": best_params,
            "n_estimators_final": n_estimators_final,
            "cv_final_roc_auc_mean": summary["cv_final"]["roc_auc_mean"],
            "cv_final_roc_auc_std": summary["cv_final"]["roc_auc_std"],
        },
    )

    # Comparativa candidato vs final
    candidate_path = ROOT / "04-modelado" / "salida_fase4" / "metrics_gbdt.json"
    candidate = json.load(open(candidate_path, encoding="utf-8"))["lightgbm_candidate"]
    comp = pd.DataFrame(
        [
            {
                "modelo": "Candidato v1 (240 features)",
                "roc_auc": candidate["val"]["roc_auc"],
                "pr_auc": candidate["val"]["pr_auc"],
                "ks": candidate["val"]["ks"],
                "costo_optimo_pen": candidate["val"]["threshold_optimal_cost"]["cost_per_applicant_pen"],
                "n_features": 240,
            },
            {
                "modelo": f"Final Fase 5 ({chosen})",
                "roc_auc": val_metrics["roc_auc"],
                "pr_auc": val_metrics["pr_auc"],
                "ks": val_metrics["ks"],
                "costo_optimo_pen": opt_val["min_cost_per_applicant"],
                "n_features": len(features),
            },
        ]
    )
    comp.to_csv(SALIDA_DIR / "comparativa_final.csv", index=False)
    print(
        f"[optimization] FINAL: AUC={val_metrics['roc_auc']:.5f} PR={val_metrics['pr_auc']:.5f} "
        f"KS={val_metrics['ks']:.5f} costo={opt_val['min_cost_per_applicant']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
