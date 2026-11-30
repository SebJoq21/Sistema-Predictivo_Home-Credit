"""Auditoría de equidad, impacto dispar y proxies del modelo final de Fase 5."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.metrics import brier_score_loss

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

MIN_N = 100
ATTRIBUTES = [
    "CODE_GENDER",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "AGE_GROUP",
    "REGION_RATING_CLIENT",
    "OCCUPATION_TYPE",
    "NAME_INCOME_TYPE",
]


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    df = pd.DataFrame({"x": x, "y": y}).dropna()
    if df.empty:
        return float("nan")
    ct = pd.crosstab(df["x"], df["y"])
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return float("nan")
    chi2 = chi2_contingency(ct, correction=False)[0]
    n = ct.values.sum()
    r, k = ct.shape
    return float(np.sqrt(chi2 / (n * (min(r, k) - 1))))


def eta_squared(num: pd.Series, cat: pd.Series) -> float:
    df = pd.DataFrame({"num": pd.to_numeric(num, errors="coerce"), "cat": cat}).dropna()
    if df.empty or df["cat"].nunique() < 2:
        return float("nan")
    grand = df["num"].mean()
    ss_total = ((df["num"] - grand) ** 2).sum()
    if ss_total == 0:
        return float("nan")
    ss_between = sum(len(g) * (g["num"].mean() - grand) ** 2 for _, g in df.groupby("cat"))
    return float(ss_between / ss_total)


def association(variable: pd.Series, protected: pd.Series) -> tuple[str, float]:
    if variable.dtype.name in ("category", "object", "string", "bool") or variable.nunique() < 20:
        return "CramersV", cramers_v(variable, protected)
    return "Eta2", eta_squared(variable, protected)


def bootstrap_dir(audit: pd.DataFrame, decisions: np.ndarray, col: str, n_boot: int = 300, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(audit)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        d = audit.iloc[idx][[col]].copy()
        d["approve"] = decisions[idx]
        g = d.groupby(col, dropna=True).agg(n=("approve", "size"), rate=("approve", "mean"))
        g = g[g["n"] >= MIN_N]
        if len(g) < 2:
            continue
        values.append(float(g["rate"].min() / g["rate"].max()))
    if not values:
        return float("nan"), float("nan"), float("nan")
    return float(np.mean(values)), float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def main() -> None:
    ensure_dirs()
    print("[fairness] Cargando modelo, datos y política...", flush=True)
    Xtr, ytr, Xva, yva, atr, ava, feats, num, cats = load_base_data()
    cfg = json.load(open(SALIDA_DIR / "final_feature_config.json", encoding="utf-8"))
    Xa, Xb, features, cat_features, _ = make_feature_config(cfg["name"], Xtr, Xva, cats)
    model = joblib.load(MODELS_DIR / "modelo_final_lgbm.pkl")
    policy = json.load(open(SALIDA_DIR / "politica_decision.json", encoding="utf-8"))
    L = float(policy["lower"])
    U = float(policy["upper"])
    tau = float(json.load(open(SALIDA_DIR / "umbral_decision.json", encoding="utf-8"))["thresholds"]["optimal_oof_raw"])

    prob = model.predict_proba(Xb)[:, 1]
    decisions = prob < L
    audit = ava.copy().reset_index(drop=True)
    audit["AGE_GROUP"] = age_group(audit)
    audit["prob"] = prob
    audit["auto_approve"] = decisions
    audit["auto_reject"] = prob > U
    audit["grey"] = (prob >= L) & (prob <= U)
    audit["target"] = yva.to_numpy()

    rows = []
    for col in ATTRIBUTES:
        for group, g in audit.groupby(col, dropna=True):
            n = len(g)
            good = g[g["target"] == 0]
            bad = g[g["target"] == 1]
            rows.append(
                {
                    "atributo": col,
                    "grupo": str(group),
                    "n": n,
                    "n_good": len(good),
                    "n_bad": len(bad),
                    "base_rate": round(float(g["target"].mean()), 4),
                    "approval_rate": round(float(g["auto_approve"].mean()), 4),
                    "rejection_rate": round(float(g["auto_reject"].mean()), 4),
                    "grey_rate": round(float(g["grey"].mean()), 4),
                    "tpr_good": round(float(good["auto_approve"].mean()), 4) if len(good) else None,
                    "fpr_bad": round(float(bad["auto_approve"].mean()), 4) if len(bad) else None,
                    "brier": round(float(brier_score_loss(g["target"], g["prob"])), 5),
                    "eligible_dir": bool(n >= MIN_N and len(good) > 0 and len(bad) > 0),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(SALIDA_DIR / "auditoria_sesgos.csv", index=False)

    dir_rows = []
    for col in ATTRIBUTES:
        x = df[(df["atributo"] == col) & (df["eligible_dir"])]
        if len(x) >= 2:
            point = float(x["approval_rate"].min() / x["approval_rate"].max())
            mean, lo, hi = bootstrap_dir(audit, decisions, col)
        else:
            point = mean = lo = hi = float("nan")
        dir_rows.append(
            {
                "atributo": col,
                "dir": round(point, 4) if not np.isnan(point) else None,
                "dir_bootstrap_mean": round(mean, 4) if not np.isnan(mean) else None,
                "ci95_low": round(lo, 4) if not np.isnan(lo) else None,
                "ci95_high": round(hi, 4) if not np.isnan(hi) else None,
                "min_group_rate": round(float(x["approval_rate"].min()), 4) if len(x) else None,
                "max_group_rate": round(float(x["approval_rate"].max()), 4) if len(x) else None,
                "n_groups": int(len(x)),
                "cumple_0_8": bool(point >= 0.80) if not np.isnan(point) else False,
            }
        )
    df_dir = pd.DataFrame(dir_rows)
    df_dir.to_csv(SALIDA_DIR / "dir_bootstrap.csv", index=False)

    # Auditoría de proxies: asociación con atributos protegidos + gain del modelo
    booster = model.booster_
    gain = booster.feature_importance(importance_type="gain")
    total_gain = max(float(gain.sum()), 1e-9)
    gain_map = {f: round(100.0 * float(g) / total_gain, 4) for f, g in zip(features, gain)}
    protected = ["CODE_GENDER", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS"]
    proxy_vars = [
        "ORGANIZATION_TYPE",
        "OCCUPATION_TYPE",
        "NAME_INCOME_TYPE",
        "REGION_RATING_CLIENT",
        "REGION_RATING_CLIENT_W_CITY",
        "DAYS_BIRTH",
        "EDAD_ANIOS",
        "NAME_TYPE_SUITE",
        "EXT_SOURCE_1",
        "EXT_SOURCE_2",
        "EXT_SOURCE_3",
        "EXT_SOURCE_MEAN",
    ]
    proxy_rows = []
    for var in proxy_vars:
        if var not in audit.columns:
            continue
        best_attr, best_method, best_val = None, None, -1.0
        for p in protected:
            if p not in audit.columns:
                continue
            method, val = association(audit[var], audit[p])
            if not np.isnan(val) and val > best_val:
                best_attr, best_method, best_val = p, method, val
        proxy_rows.append(
            {
                "variable": var,
                "en_modelo_final": var in features,
                "gain_pct": gain_map.get(var, 0.0),
                "max_asociacion_protegida": round(best_val, 4) if best_val >= 0 else None,
                "atributo_protegido": best_attr,
                "metodo": best_method,
                "riesgo_proxy": (
                    "alto" if best_val >= 0.20 else ("medio" if best_val >= 0.10 else "bajo")
                )
                if best_val >= 0
                else None,
            }
        )
    df_proxy = pd.DataFrame(proxy_rows).sort_values("max_asociacion_protegida", ascending=False, na_position="last")
    df_proxy.to_csv(SALIDA_DIR / "proxy_audit.csv", index=False)

    # Figuras de paridad
    def bar_plot(col: str, title: str, path: Path) -> None:
        x = df[df["atributo"] == col].copy().sort_values("approval_rate", ascending=False)
        fig, ax = plt.subplots(figsize=(8.4, 4.8))
        colors = ["#1b5e20" if r >= 0.8 else "#b71c1c" for r in x["approval_rate"] / x["approval_rate"].max()]
        bars = ax.bar(x["grupo"].astype(str), x["approval_rate"], color=colors, alpha=0.78)
        for b, r in zip(bars, x["approval_rate"]):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{r:.1%}", ha="center", fontsize=8)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("Tasa de aprobación automática")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        plt.xticks(rotation=30, ha="right")
        fig.tight_layout()
        fig.savefig(path, dpi=300)
        plt.close(fig)

    bar_plot("CODE_GENDER", "Paridad de aprobación por género — Modelo final", FIG_DIR / "F5_04_paridad_genero.png")
    bar_plot("NAME_EDUCATION_TYPE", "Paridad de aprobación por educación — Modelo final", FIG_DIR / "F5_05_paridad_educacion.png")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, col, title in [
        (axes[0], "AGE_GROUP", "Edad (≤30 vs >30)"),
        (axes[1], "REGION_RATING_CLIENT", "Rating regional (proxy)"),
    ]:
        x = df[df["atributo"] == col].copy().sort_values("grupo")
        ax.bar(x["grupo"].astype(str), x["approval_rate"], color="#1565c0", alpha=0.75)
        for i, r in enumerate(x["approval_rate"]):
            ax.text(i, r + 0.01, f"{r:.1%}", ha="center", fontsize=8)
        ax.set_ylim(0, 1.0)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Paridad de aprobación por edad y región — Modelo final", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "F5_06_paridad_edad_region.png", dpi=300)
    plt.close(fig)

    summary = {
        "policy": {"lower": L, "upper": U, "threshold_tau": tau},
        "dir": {r["atributo"]: r for r in df_dir.to_dict(orient="records")},
        "verdict": {
            "gender": bool(df_dir.loc[df_dir["atributo"] == "CODE_GENDER", "cumple_0_8"].iloc[0]),
            "education": bool(df_dir.loc[df_dir["atributo"] == "NAME_EDUCATION_TYPE", "cumple_0_8"].iloc[0]),
            "age": bool(df_dir.loc[df_dir["atributo"] == "AGE_GROUP", "cumple_0_8"].iloc[0]),
            "note": "DIR < 0.80 se documenta como riesgo residual; no se declara equidad si no se cumple.",
        },
        "proxy_top": df_proxy.head(8).to_dict(orient="records"),
    }
    save_json(SALIDA_DIR / "fairness_summary.json", summary)
    print(df_dir.to_string(index=False), flush=True)
    print("[fairness] Artefactos guardados.", flush=True)


if __name__ == "__main__":
    main()
