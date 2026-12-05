# Fase 6: Despliegue / Implementación Analítica (CRISP-DM) — Informe Completo

**Universidad Nacional Mayor de San Marcos** · Facultad de Ingeniería de Sistemas e Informática · Escuela Profesional de Ingeniería de Software  
**Asignatura:** Minería de Datos · **Docente:** Pedro Martín Lezama Gonzales · **Grupo 12**  
**Integrantes:** Gabriel Sonny De la Cruz Aguilar · Diego Martin Arevalo Mauricio · Sebastian Joaquin Chicata Serrato · David Sebastian Piñarreta Rojas · Ashley Elizabeth Bayona Vera

---

## 1. Introducción y Alcance de la Fase 6

La Fase 6 de la metodología CRISP-DM (**Despliegue / Implementación Analítica**) consolida el modelo final congelado en la Fase 5 (`models/modelo_final_lgbm.pkl`, `fase5-v1.0`, $239$ variables autorizadas, $805$ árboles) en un microservicio REST reproducible y auditable, documenta el plan de monitoreo y mantenimiento, y presenta el cierre integral del proyecto.

> **Condición de gobernanza:** En estricto cumplimiento de la *Model Card* (`05-evaluacion/docs/model_card.md`) y `handoff_fase6.json`, el servicio desplegado opera como **prototipo académico**. No está aprobado para uso en producción real sin mitigación previa de sesgos (`DIR < 0.80` en educación, edad, región y ocupación) y revisión legal.

---

## 2. Plan de Despliegue (Rúbrica 6.1)

### 2.1 Consolidación del Servicio de Inferencia (`FastAPI` v1.0)

Se actualizó [`services/inference-service/main.py`](../../services/inference-service/main.py) desde el borrador de Fase 4 (`0.4.0-fase4`) a la versión consolidada **`1.0.0-fase6`**, incorporando todos los requisitos del *handoff* de Fase 5:

* **Artefactos finales por defecto:** carga `models/modelo_final_lgbm.pkl` y `models/metadata_inferencia_final.json` (239 variables, incluyendo `OCCUPATION_GROUP` y excluyendo `CODE_GENDER`, `NAME_EDUCATION_TYPE`, `NAME_FAMILY_STATUS` y `NAME_TYPE_SUITE`).
* **Política tricotómica definitiva:** aplica los umbrales OOF de Fase 5 (`p < 0.3584` → `APROBAR_AUTOMATICO`; `0.3584 ≤ p ≤ 0.5916` → `ZONA_GRIS_REVISION_MANUAL`; `p > 0.5916` → `RECHAZAR_AUTOMATICO`).
* **Calibración bayesiana en tiempo real:** además del score *raw* (`probabilidad_impago`), devuelve la Probabilidad de Default calibrada (`probabilidad_default_calibrada`) mediante la transformación de **Saerens-Elkan** ($w = 11.3871$).
* **Cumplimiento de Ley N.° 29733:** validador estricto en Pydantic v2 que **rechaza con `HTTP 422`** cualquier payload que contenga campos PII (`dni`, `nombre`, `apellido`, `email`, `telefono`, `direccion`, `ruc`, `pasaporte`) y garantiza logs exclusivamente seudonimizados (`sk_id_curr`).
* **Transparencia y OpenAPI:** los endpoints `GET /health` y `GET /model/info` exponen versión, hash SHA-256, métricas de validación, veredicto de equidad y la advertencia explícita de prototipo académico.

### 2.2 Contenerización Reproducible (`Docker`)

Se actualizaron [`docker-compose.yml`](../../docker-compose.yml), [`.env.example`](../../.env.example) y [`services/inference-service/Dockerfile`](../../services/inference-service/Dockerfile) para apuntar a `modelo_final_lgbm.pkl` y `metadata_inferencia_final.json`, manteniendo:
* Imagen base `python:3.11-slim` con `libgomp1`.
* Usuario sin privilegios (`appuser`, UID `10001`).
* Volumen de modelos montado en solo lectura (`./models:/app/models:ro`).
* `HEALTHCHECK` automático cada 30 segundos sobre `GET /health`.

### 2.3 Resultados de Pruebas Extremo a Extremo (E2E) y Benchmark de Latencia

La suite automatizada [`06-despliegue/scripts/test_e2e_inference.py`](../scripts/test_e2e_inference.py) se ejecutó contra el servicio actualizado utilizando perfiles reales de `val.parquet`. La evidencia completa se encuentra en [`06-despliegue/salida_fase6/e2e_and_benchmark_results.json`](../salida_fase6/e2e_and_benchmark_results.json).

| Caso de Prueba E2E | Validación Ejecutada | Resultado |
| :--- | :--- | :---: |
| **`E2E-01` Health Check** | `GET /health` retorna `status="ok"`, `model_loaded=true` y `modelo_final_lgbm.pkl`. | **PASS** |
| **`E2E-02` Metadatos y Gobernanza** | `GET /model/info` confirma 239 variables, 4 variables excluidas y zona gris `[0.3584, 0.5916]`. | **PASS** |
| **`E2E-03` Decisión Tricotómica** | `POST /predict` clasifica correctamente perfiles reales en Aprobar (`396899`, $p=0.3025$, $PD_{\text{cal}}=3.67\%$), Zona Gris (`345558`, $p=0.3753$, $PD_{\text{cal}}=5.01\%$) y Rechazar (`220127`, $p=0.6754$, $PD_{\text{cal}}=15.45\%$). | **PASS** |
| **`E2E-04` Resiliencia ante `NaN`** | `POST /predict` con payload vacío (`100% NaN`) responde `HTTP 200` sin excepciones. | **PASS** |
| **`E2E-05` Protección PII (Ley 29733)** | `POST /predict` con `dni` y `nombre` es rechazado con `HTTP 422 Unprocessable Entity`. | **PASS** |
| **`E2E-06` Inferencia por Lotes** | `POST /predict/batch` evalúa 50 solicitudes simultáneas en una sola petición. | **PASS** |
| **`E2E-07` Auditoría de Logs** | Inspección de todos los logs emitidos confirma $0$ registros de PII. | **PASS** |

**Benchmark de Latencia con *Warm-up* (10 llamadas de calentamiento + 100 peticiones individuales + 10 lotes de 50):**

| Escenario | Media | p50 (Mediana) | p95 | p99 | Rendimiento |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`POST /predict` (E2E cliente)** | $85.23\text{ ms}$ | $80.73\text{ ms}$ | $105.59\text{ ms}$ | $140.68\text{ ms}$ | $\approx 11.7\text{ req/s}$ |
| **`POST /predict` (solo servidor)** | $80.22\text{ ms}$ | $76.34\text{ ms}$ | $101.26\text{ ms}$ | $113.81\text{ ms}$ | — |
| **`POST /predict/batch` (50 solic.)** | $110.62\text{ ms}$ | $105.00\text{ ms}$ | $134.95\text{ ms}$ | — | **$2.21\text{ ms}$ / solicitante** |

---

## 3. Plan de Monitoreo y Mantenimiento (Rúbrica 6.2)

El detalle operativo completo se encuentra en [`plan_monitoreo_mantenimiento.md`](plan_monitoreo_mantenimiento.md). En síntesis, establece vigilancia sobre cinco ejes:
1. **Deriva de datos y scores:** PSI mensual sobre las Top-5 variables (`EXT_SOURCE_*`, `ORGANIZATION_TYPE`, ratios financieros) y semanal sobre el score (alerta amarilla $\ge 0.10$, roja $\ge 0.25$).
2. **Calibración y discriminación:** seguimiento trimestral de Brier Score calibrado, tasa de mora observada vs. $\overline{PD}_{\text{cal}}$, `ROC-AUC` ($\ge 0.75$) y `KS` ($\ge 0.40$).
3. **Capacidad operativa de Zona Gris:** monitoreo semanal para mantener la derivación manual cerca del $25\%$ (alerta roja si supera $35\%$).
4. **Equidad (`DIR`):** monitoreo mensual por subgrupos protegidos, condicionando cualquier paso a producción a la mitigación de proxies (`ORGANIZATION_TYPE` y `REGION_RATING_CLIENT`).
5. **Privacidad y disponibilidad:** alerta inmediata ante cualquier registro de PII en logs o latencia p95 $> 500\text{ ms}$.

---

## 4. Informe Final del Proyecto — Resumen Ejecutivo CRISP-DM (Rúbrica 6.3)

| Fase CRISP-DM | Logro Principal | Evidencia Clave |
| :--- | :--- | :--- |
| **Fase 1: Comprensión del Negocio** | Definición del problema de riesgo crediticio, matriz de costos ($\text{FN}=\text{S/ }1{,}800$, $\text{FP}=\text{S/ }150$), metas del Charter ($\text{ROC-AUC} \ge 0.75$) y marco legal (Ley 29733 / SBS). | `01-comprension-negocio-datos/` |
| **Fase 2: Comprensión de los Datos** | Auditoría de 7 tablas relacionales ($307{,}511$ solicitudes, $8.07\%$ de mora), detección de ausencia informativa (MNAR/MAR) y anomalías (`DAYS_EMPLOYED = 365243`). | `02-comprension-datos/` |
| **Fase 3: Preparación de los Datos** | Consolidación relacional, ingeniería de ratios financieros y scores externos, banderas `FALTA_*` y partición estratificada disjunta 80/20 (`train`/`val`) sin *data leakage*. | `03-preparacion-datos/`, `data/processed/` |
| **Fase 4: Modelado** | Escalera de 4 modelos (`Dummy`, `LogReg`, `XGBoost`, `LightGBM`), CV 5-Fold, pruebas de significancia, calibración Saerens-Elkan y borrador de API FastAPI. | `04-modelado/docs/04_informe_modelado.md` |
| **Fase 5: Evaluación** | Modelo final LightGBM (239 features, `ROC-AUC = 0.78784`, `KS = 0.43786`), zona gris OOF `[0.3584, 0.5916]` (costo **S/ 59.23**, **$-59.24\%$**), auditoría de sesgos, SHAP y *Model Card*. | `05-evaluacion/docs/05_informe_evaluacion.md` |
| **Fase 6: Despliegue** | Consolidación de API FastAPI `v1.0.0-fase6`, Docker, 7/7 pruebas E2E aprobadas, benchmark real de latencia ($2.21\text{ ms}$/solic. en batch) y plan de monitoreo. | `06-despliegue/docs/06_informe_despliegue.md` |

---

## 5. Revisión del Proyecto y Próximos Pasos (Rúbrica 6.4)

### 5.1 Qué funcionó bien
* **Integración relacional y anti-leakage:** las tablas secundarias (`bureau`, `previous_application`, `POS_CASH`, `installments`, `credit_card`) y los ratios derivados permitieron superar ampliamente la meta de `ROC-AUC = 0.75`.
* **Enfoque económico + Zona Gris:** pasar de un corte binario (costo S/ $79.62$, $16{,}685$ FP) a una política tricotómica con $25.36\%$ de revisión manual redujo el costo esperado a **S/ $59.23$** por solicitante y automatizó el $74.64\%$ de las decisiones.
* **Rigor ético y normativo:** la auditoría de equidad y SHAP detectaron que excluir variables protegidas no basta si existen *proxies* socioeconómicos, evitando sobredimensionar el alcance del prototipo.

### 5.2 Próximos pasos para una eventual versión productiva
1. Ejecutar una iteración de mitigación de sesgos evaluando la exclusión o regularización de `ORGANIZATION_TYPE` y `REGION_RATING_CLIENT`.
2. Validar el modelo sobre datos recientes (*Out-of-Time*) para verificar estabilidad temporal frente a 2018.
3. Integrar el microservicio `inference-service` con un *API Gateway* autenticado (TLS, JWT/mTLS, *rate limiting*) y conectar las métricas de monitoreo a Prometheus/Grafana.
4. Someter la *Model Card* actualizada a aprobación legal y del Comité de Riesgos bajo la Resolución SBS N.° 3780-2011.
