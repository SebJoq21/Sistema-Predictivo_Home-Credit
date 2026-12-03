# 05 — Evaluación (CRISP-DM Fase 5) — Grupo 12

**Proyecto:** Sistema Predictivo de Riesgo Crediticio (Home Credit Default Risk)  
**Estado:** Fase 5 completada — modelo final congelado como prototipo académico  
**Modelo final:** `models/modelo_final_lgbm.pkl` (LightGBM, 239 features, 805 árboles)

---

## Resultados principales

| Indicador | Valor |
| :--- | ---: |
| ROC-AUC val | **0.78784** |
| PR-AUC val | **0.28784** |
| KS val | **0.43786** |
| MCC (umbral 0.455) | 0.25311 |
| Costo por solicitante (umbral 0.455) | S/ 79.62 |
| Zona gris | [0.3584, 0.5916] |
| Automatización | 74.64% (≈75%) |
| Costo por solicitante con revisión (α=0.5) | S/ 59.23 |
| DIR género | 0.8283 (PASS) |
| DIR educación | 0.6608 (FAIL) |
| DIR edad | 0.6060 (FAIL) |

**Veredicto:** modelo técnicamente sólido, pero **no equitativo** según la regla de cuatro quintos en la mayoría de atributos. No aprobado para producción sin mitigación y revisión legal.

---

## Estructura

```text
05-evaluacion/
├── README.md
├── fase5_evaluacion.ipynb
├── docs/
│   ├── 05_informe_evaluacion.md
│   ├── 05-EVALUACION.pdf
│   ├── reporte_metricas.md / .pdf
│   ├── reporte_auditoria_sesgos.md / .pdf
│   ├── shap_report.md / .pdf
│   ├── justificacion_umbral.md / .docx
│   ├── reglas_zona_gris.md / .docx
│   └── model_card.md / .pdf
├── figuras/
├── scripts/
└── salida_fase5/
```

---

## Artefactos clave

| Artefacto | Contenido |
| :--- | :--- |
| `models/modelo_final_lgbm.pkl` | Modelo final serializado |
| `models/metadata_inferencia_final.json` | Contrato de inferencia para Fase 6 |
| `salida_fase5/best_params.json` | Hiperparámetros y configuración final |
| `salida_fase5/final_feature_config.json` | 239 features y reglas de gobernanza |
| `salida_fase5/metricas_evaluacion_final.json` | Métricas CV y hold-out |
| `salida_fase5/umbral_decision.json` | Umbral raw, PD calibrada y costo |
| `salida_fase5/politica_decision.json` | Reglas de zona gris y escenarios |
| `salida_fase5/auditoria_sesgos.csv` | Métricas por grupo |
| `salida_fase5/dir_bootstrap.csv` | DIR con intervalos de confianza |
| `salida_fase5/proxy_audit.csv` | Auditoría de proxies |
| `salida_fase5/shap_top5_por_perfil.csv` | Top-5 SHAP por perfil |
| `salida_fase5/shap_proxy_audit.csv` | Contribución SHAP por grupo |
| `salida_fase5/tablas/ablacion_gobernanza_fase5.csv` | Ablación de variables |
| `salida_fase5/optuna_trials.csv` | Búsqueda de hiperparámetros |
| `salida_fase5/handoff_fase6.json` | Paquete de entrega a Fase 6 |

---

## Reproducibilidad

Desde la raíz del repositorio:

```powershell
# Dependencias
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt

# 1. Ablación de gobernanza y elección de features
.\.venv\Scripts\python.exe -B 05-evaluacion\scripts\run_ablation.py

# 2. Optimización y modelo final
.\.venv\Scripts\python.exe -B 05-evaluacion\scripts\run_optimization.py

# 3. Umbral OOF, zona gris y figuras
.\.venv\Scripts\python.exe -B 05-evaluacion\scripts\run_threshold_policy.py

# 4. Auditoría de sesgos
.\.venv\Scripts\python.exe -B 05-evaluacion\scripts\run_fairness_audit.py

# 5. SHAP
.\.venv\Scripts\python.exe -B 05-evaluacion\scripts\run_shap.py

# 6. PDFs, DOCX y notebook
.\.venv\Scripts\python.exe -B 05-evaluacion\scripts\build_deliverables_fase5.py
```

---

## Decisiones de gobernanza

- Se eliminó `NAME_TYPE_SUITE`.
- `OCCUPATION_TYPE` se reemplazó por `OCCUPATION_GROUP` (seis macro-grupos).
- `REGION_RATING_CLIENT` se mantiene, pero se documenta como proxy de alto riesgo (DIR 0.5621).
- `ORGANIZATION_TYPE` se mantiene; es el proxy de mayor gain (7.44%) y asociación con género (0.3208).
- `NAME_TYPE_SUITE` y `OCCUPATION_TYPE` raw quedan fuera del modelo final.

---

## Limitaciones

- Datos de 2018; sin validación temporal.
- Sin *reject inference*.
- DIR < 0.80 en educación, edad, estado civil, región, ocupación e ingreso.
- Costos FN/FP y revisión manual son supuestos del Business Case.
- Automatización 74.64%, ligeramente por debajo de 75%.
- El modelo es un prototipo académico; no debe usarse en producción sin aprobación legal.

---

## Handoff a Fase 6

Entregar a Fase 6:
- `models/modelo_final_lgbm.pkl`
- `models/metadata_inferencia_final.json`
- `salida_fase5/final_feature_config.json`
- `salida_fase5/umbral_decision.json`
- `salida_fase5/politica_decision.json`
- `docs/model_card.md`
- `docs/reporte_auditoria_sesgos.pdf`
- `shap_top5_por_perfil.csv`
- `shap_proxy_audit.csv`
