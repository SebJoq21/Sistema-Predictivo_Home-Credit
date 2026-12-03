# Sistema Predictivo de Riesgo Crediticio — Home Credit Default Risk

**Grupo 12 — UNMSM, Facultad de Ingeniería de Sistemas e Informática**  
**Curso:** Minería de Datos — **Docente:** Pedro Martín Lezama Gonzales

Proyecto CRISP-DM para estimar la probabilidad de incumplimiento (`TARGET=1`) de solicitantes de crédito y apoyar la originación con una política tricotómica: aprobación automática, revisión manual y rechazo automático.

---

## Fases del proyecto

| Fase | Carpeta | Estado |
| :--- | :--- | :--- |
| 1. Comprensión del negocio y datos | `01-comprension-negocio-datos/` | Completa |
| 2. Comprensión de datos | `02-comprension-datos/` | Completa |
| 3. Preparación de datos | `03-preparacion-datos/` | Completa |
| 4. Modelado | `04-modelado/` | Completa (candidato v1 documentado) |
| 5. Evaluación | `05-evaluacion/` | Completa (modelo final + model card) |
| 6. Implementación analítica | `06-despliegue/` | Pendiente |
| 7. Cierre | — | Pendiente |

---

## Resultados principales de Fase 5

| Indicador | Valor |
| :--- | ---: |
| Modelo final | LightGBM, 239 features, 805 árboles |
| ROC-AUC val | 0.78784 |
| PR-AUC val | 0.28784 |
| KS val | 0.43786 |
| Costo por solicitante (umbral 0.455) | S/ 79.62 |
| Zona gris | [0.3584, 0.5916] |
| Automatización | 74.64% (≈75%) |
| Costo con revisión manual (α=0.5) | S/ 59.23 |
| DIR género | 0.8283 (PASS) |
| DIR educación | 0.6608 (FAIL) |

**Veredicto:** modelo técnicamente sólido, pero no equitativo según la regla de cuatro quintos en la mayoría de atributos. No aprobado para producción sin mitigación y revisión legal.

---

## Entregables clave

- `05-evaluacion/docs/05-EVALUACION.pdf`: informe completo de evaluación.
- `05-evaluacion/docs/model_card.md` / `.pdf`: ficha de auditoría del modelo.
- `05-evaluacion/docs/reporte_metricas.pdf`: métricas y matriz de confusión.
- `05-evaluacion/docs/reporte_auditoria_sesgos.pdf`: auditoría de equidad.
- `05-evaluacion/docs/shap_report.pdf`: explicabilidad global y local.
- `05-evaluacion/docs/justificacion_umbral.docx`: justificación económica del umbral.
- `05-evaluacion/docs/reglas_zona_gris.docx`: reglas de revisión humana.
- `models/modelo_final_lgbm.pkl`: modelo final serializado.
- `models/metadata_inferencia_final.json`: contrato de inferencia para Fase 6.

---

## Reproducibilidad

```powershell
# Entorno
python -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt

# Fase 3: preparación (si no existen los Parquet)
.\.venv\Scripts\python.exe 03-preparacion-datos\scripts\build_dataset.py
.\.venv\Scripts\python.exe 03-preparacion-datos\scripts\split_dataset.py

# Fase 4: modelado
.\.venv\Scripts\python.exe 04-modelado\scripts\train_baseline.py
.\.venv\Scripts\python.exe 04-modelado\scripts\train_gbdt.py
.\.venv\Scripts\python.exe 04-modelado\scripts\cross_validation.py
.\.venv\Scripts\python.exe 04-modelado\scripts\evaluate_statistical_tests.py
.\.venv\Scripts\python.exe 04-modelado\scripts\generate_figures.py

# Fase 5: evaluación
.\.venv\Scripts\python.exe -B 05-evaluacion\scripts\run_ablation.py
.\.venv\Scripts\python.exe -B 05-evaluacion\scripts\run_optimization.py
.\.venv\Scripts\python.exe -B 05-evaluacion\scripts\run_threshold_policy.py
.\.venv\Scripts\python.exe -B 05-evaluacion\scripts\run_fairness_audit.py
.\.venv\Scripts\python.exe -B 05-evaluacion\scripts\run_shap.py
.\.venv\Scripts\python.exe -B 05-evaluacion\scripts\build_final_metadata.py
.\.venv\Scripts\python.exe -B 05-evaluacion\scripts\build_deliverables_fase5.py
```

---

## Nota de gobernanza

El dataset es público y seudonimizado (`SK_ID_CURR`). No se usan nombres, DNI, direcciones ni teléfonos. El modelo excluye `CODE_GENDER`, `NAME_EDUCATION_TYPE`, `NAME_FAMILY_STATUS` y `NAME_TYPE_SUITE`. El uso real requiere revisión de Riesgos, Cumplimiento y Legal.
