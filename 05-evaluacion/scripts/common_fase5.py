"""Utilidades comunes de la Fase 5: carga, métricas, calibración y política de decisión."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FASE4_SCRIPTS = ROOT / "04-modelado" / "scripts"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(FASE4_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(FASE4_SCRIPTS))

from data_loader import get_authorized_features, find_optimal_cost_threshold  # noqa: E402
from utils.custom_metrics import expected_cost, ks_statistic  # noqa: E402

PROCESSED_DIR = ROOT / "data" / "processed"
SALIDA_DIR = ROOT / "05-evaluacion" / "salida_fase5"
FIG_DIR = ROOT / "05-evaluacion" / "figuras"
MODELS_DIR = ROOT / "models"

AUDIT_COLUMNS = [
    "SK_ID_CURR",
    "TARGET",
    "CODE_GENDER",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "EDAD_ANIOS",
    "DAYS_BIRTH",
    "REGION_RATING_CLIENT",
    "REGION_RATING_CLIENT_W_CITY",
    "OCCUPATION_TYPE",
    "ORGANIZATION_TYPE",
    "NAME_INCOME_TYPE",
    "NAME_TYPE_SUITE",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
    "EXT_SOURCE_MEAN",
]

OCCUPATION_GROUP_MAP = {
    "Laborers": "manual",
    "Low-skill Laborers": "manual",
    "Drivers": "manual",
    "Security staff": "manual",
    "Cleaning staff": "service",
    "Cooking staff": "service",
    "Waiters/barmen staff": "service",
    "Private service staff": "service",
    "Sales staff": "sales",
    "Realty agents": "sales",
    "Core staff": "office",
    "Secretaries": "office",
    "HR staff": "office",
    "Accountants": "professional",
    "Managers": "management",
    "High skill tech staff": "professional",
    "IT staff": "professional",
    "Medicine staff": "professional",
}


def ensure_dirs() -> None:
    SALIDA_DIR.mkdir(parents=True, exist_ok=True)
    (SALIDA_DIR / "tablas").mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def save_json(path: Path, data: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_base_data() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame, list[str], list[str], list[str]]:
    """Carga train/val con las 240 features autorizadas y las columnas de auditoría."""
    feature_cols, num_cols, cat_cols, _ = get_authorized_features()
    read_cols = list(dict.fromkeys(["SK_ID_CURR", "TARGET"] + feature_cols + AUDIT_COLUMNS))
    train = pd.read_parquet(PROCESSED_DIR / "train.parquet", columns=read_cols)
    val = pd.read_parquet(PROCESSED_DIR / "val.parquet", columns=read_cols)

    assert len(set(train["SK_ID_CURR"]).intersection(set(val["SK_ID_CURR"]))) == 0

    for c in cat_cols:
        train[c] = train[c].astype("category")
        cats = train[c].cat.categories
        val[c] = pd.Categorical(val[c], categories=cats)

    for c in num_cols:
        if train[c].dtype == np.float64:
            train[c] = train[c].astype(np.float32)
            val[c] = val[c].astype(np.float32)

    audit_train = train[["SK_ID_CURR", "TARGET"] + [c for c in AUDIT_COLUMNS if c not in ("SK_ID_CURR", "TARGET")]].copy()
    audit_val = val[["SK_ID_CURR", "TARGET"] + [c for c in AUDIT_COLUMNS if c not in ("SK_ID_CURR", "TARGET")]].copy()

    X_train = train[feature_cols].copy()
    X_val = val[feature_cols].copy()
    y_train = train["TARGET"].astype(np.int8)
    y_val = val["TARGET"].astype(np.int8)
    return X_train, y_train, X_val, y_val, audit_train, audit_val, feature_cols, num_cols, cat_cols


def add_occupation_group(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    raw = out["OCCUPATION_TYPE"].astype("object")
    grouped = raw.map(OCCUPATION_GROUP_MAP).fillna("unknown")
    out["OCCUPATION_GROUP"] = pd.Categorical(grouped, categories=sorted(grouped.unique()))
    return out


def make_feature_config(
    name: str,
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    cat_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str], dict]:
    """Construye un conjunto de features según la decisión de gobernanza."""
    drop: list[str] = []
    add_group = False
    if name == "base_240":
        pass
    elif name == "sin_name_type_suite":
        drop = ["NAME_TYPE_SUITE"]
    elif name == "sin_occupation":
        drop = ["OCCUPATION_TYPE"]
    elif name == "sin_ambas":
        drop = ["NAME_TYPE_SUITE", "OCCUPATION_TYPE"]
    elif name == "sin_ambas_region":
        drop = ["NAME_TYPE_SUITE", "OCCUPATION_TYPE", "REGION_RATING_CLIENT", "REGION_RATING_CLIENT_W_CITY"]
    elif name == "occupation_agrupada":
        drop = ["NAME_TYPE_SUITE", "OCCUPATION_TYPE"]
        add_group = True
    elif name == "occupation_agrupada_region":
        drop = ["NAME_TYPE_SUITE", "OCCUPATION_TYPE", "REGION_RATING_CLIENT", "REGION_RATING_CLIENT_W_CITY"]
        add_group = True
    else:
        raise ValueError(f"Configuración desconocida: {name}")

    Xtr = X_train.copy()
    Xva = X_val.copy()
    if add_group:
        Xtr = add_occupation_group(Xtr)
        Xva = add_occupation_group(Xva)
    Xtr = Xtr.drop(columns=drop, errors="ignore").copy()
    Xva = Xva.drop(columns=drop, errors="ignore").copy()

    features = Xtr.columns.tolist()
    cats = [c for c in cat_cols if c in features]
    if add_group:
        cats = cats + ["OCCUPATION_GROUP"]
        Xtr["OCCUPATION_GROUP"] = Xtr["OCCUPATION_GROUP"].astype("category")
        cats_values = Xtr["OCCUPATION_GROUP"].cat.categories
        Xva["OCCUPATION_GROUP"] = pd.Categorical(Xva["OCCUPATION_GROUP"], categories=cats_values)
    config = {"name": name, "dropped": drop, "added": ["OCCUPATION_GROUP"] if add_group else [], "n_features": len(features)}
    return Xtr, Xva, features, cats, config


def calibrate_saerens_elkan(p: np.ndarray, weight: float) -> np.ndarray:
    p_c = np.clip(np.asarray(p), 1e-7, 1 - 1e-7)
    return (p_c / weight) / (1 - p_c + (p_c / weight))


def dir_by_group(audit: pd.DataFrame, decisions: np.ndarray, group_col: str, min_n: int = 100) -> dict:
    """DIR = min(tasa de aprobación) / max(tasa de aprobación) entre grupos elegibles."""
    df = audit[[group_col]].copy()
    df["approve"] = decisions.astype(bool)
    g = df.groupby(group_col, dropna=True).agg(n=("approve", "size"), rate=("approve", "mean"))
    g = g[g["n"] >= min_n]
    if len(g) < 2:
        return {"group_col": group_col, "dir": None, "groups": g.reset_index().to_dict(orient="records")}
    return {
        "group_col": group_col,
        "dir": round(float(g["rate"].min() / g["rate"].max()), 4),
        "groups": g.reset_index().to_dict(orient="records"),
    }


def age_group(audit: pd.DataFrame) -> pd.Series:
    return pd.Series(np.where(audit["EDAD_ANIOS"] <= 30, "<=30", ">30"), index=audit.index, name="AGE_GROUP")


def policy_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    lower: float,
    upper: float,
    cost_fn: float = 1800.0,
    cost_fp: float = 150.0,
    cost_review: float = 5.0,
    manual_alpha: float = 0.5,
) -> dict:
    """Métricas de la política tricotómica con escenario de revisión manual."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob)
    approve = y_prob < lower
    reject = y_prob > upper
    grey = (~approve) & (~reject)

    fn = int(np.sum((y_true == 1) & approve))
    fp = int(np.sum((y_true == 0) & reject))
    auto_cost = float(fn * cost_fn + fp * cost_fp)

    p_g = y_prob[grey]
    if len(p_g):
        expected_auto = np.minimum(p_g * cost_fn, (1 - p_g) * cost_fp)
        grey_cost = float((cost_review * len(p_g)) + (1 - manual_alpha) * expected_auto.sum())
    else:
        grey_cost = 0.0

    total_cost = auto_cost + grey_cost
    n = len(y_true)
    return {
        "lower": round(float(lower), 4),
        "upper": round(float(upper), 4),
        "approval_rate": round(float(approve.mean()), 4),
        "grey_rate": round(float(grey.mean()), 4),
        "rejection_rate": round(float(reject.mean()), 4),
        "automation_rate": round(float(approve.mean() + reject.mean()), 4),
        "fn_auto": fn,
        "fp_auto": fp,
        "n_grey": int(grey.sum()),
        "auto_cost_pen": round(auto_cost, 2),
        "grey_cost_pen": round(grey_cost, 2),
        "total_cost_pen": round(total_cost, 2),
        "cost_per_applicant_pen": round(total_cost / n, 4),
        "manual_alpha": manual_alpha,
        "cost_review_pen": cost_review,
    }


def cost_curve(y_true: np.ndarray, y_prob: np.ndarray, thresholds: Iterable[float] | None = None) -> pd.DataFrame:
    if thresholds is None:
        thresholds = np.round(np.arange(0.01, 0.991, 0.005), 3)
    rows = []
    for thr in thresholds:
        c = expected_cost(y_true, y_prob, threshold=float(thr))
        rows.append(
            {
                "threshold": round(float(thr), 4),
                "approval_rate": round(float(np.mean(np.asarray(y_prob) < thr)), 4),
                "fn": c["fn"],
                "fp": c["fp"],
                "total_cost_pen": c["total_cost"],
                "cost_per_applicant_pen": c["cost_per_applicant"],
            }
        )
    return pd.DataFrame(rows)


def bootstrap_ci(y_true: np.ndarray, y_prob: np.ndarray, metric_fn, n_boot: int = 500, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    n = len(y_true)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        try:
            values.append(float(metric_fn(y_true[idx], y_prob[idx])))
        except Exception:
            continue
    if not values:
        return float("nan"), float("nan"), float("nan")
    return float(np.mean(values)), float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def metrics_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        confusion_matrix,
        f1_score,
        matthews_corrcoef,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 5),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 5),
        "ks": round(float(ks_statistic(y_true, y_prob)), 5),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 5),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 5),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 5),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "total_cost_pen": round(float(fn * 1800 + fp * 150), 2),
        "cost_per_applicant_pen": round(float((fn * 1800 + fp * 150) / len(y_true)), 4),
    }
