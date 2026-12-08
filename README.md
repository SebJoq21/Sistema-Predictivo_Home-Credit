# Sistema Predictivo de Riesgo Crediticio — Home Credit Default Risk

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7-2E8B57?style=flat)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?style=flat&logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat&logo=docker&logoColor=white)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-FF6F00?style=flat)
![Methodology](https://img.shields.io/badge/Methodology-CRISP--DM-6A1B9A?style=flat)

Sistema **end-to-end de scoring crediticio** bajo metodología **CRISP-DM (Fases 1 a 6)** para estimar la probabilidad de incumplimiento (`TARGET = 1`) de solicitantes de crédito, optimizar la decisión de originación mediante una **política tricotómica sensible a costos** (*aprobación automática, revisión manual en zona gris y rechazo automático*) y desplegar el modelo en un **microservicio REST contenerizado** con calibración probabilística, explicabilidad y controles de privacidad y equidad.

---

## Aspectos Destacados e Impacto

| Dimensión | Resultado Clave |
| :--- | :--- |
| **Escala e Ingeniería de Datos** | Integración de **7 tablas relacionales** (**307,511 solicitudes**, 8.07% mora) en **239 variables autorizadas** con validación estratificada 80/20 libre de *data leakage*. |
| **Rendimiento Predictivo** | **LightGBM final** (805 árboles): **ROC-AUC = 0.7878**, **PR-AUC = 0.2878**, **KS = 0.4379** (supera la meta de negocio `ROC-AUC ≥ 0.75` y vence al baseline con `p < 0.001`). |
| **Impacto Económico** | La política tricotómica con zona gris `[0.3584, 0.5916]` reduce el costo esperado por solicitante a **S/ 59.23** (**−59.24%** frente a aprobar a todos y **−25.6%** frente al corte binario de S/ 79.62), automatizando el **74.64%** de decisiones. |
| **Despliegue y Latencia** | Microservicio **FastAPI + Docker** (`v1.0.0-fase6`) con calibración bayesiana **Saerens-Elkan**, **7/7 pruebas E2E aprobadas** y latencia de **2.21 ms/solicitante** en inferencia por lotes (`p50 = 80.73 ms` individual). |
| **IA Responsable y Gobernanza** | Explicabilidad global/local con **SHAP**, *Model Card*, bloqueo de PII en API (`HTTP 422`, Ley N.° 29733) y auditoría formal de sesgos (*Disparate Impact Ratio* y análisis de *proxies* socioeconómicos). |

---

## Arquitectura del Sistema

```mermaid
flowchart LR
    A["7 Tablas Relacionales<br/>Home Credit (307,511 solic.)"] --> B["ETL & Feature Engineering<br/>239 features + flags MNAR/MAR"]
    B --> C["Modelado & Optimización<br/>LightGBM (5-Fold CV + Optuna)"]
    C --> D["Evaluación & Gobernanza<br/>SHAP · Fairness (DIR) · Model Card"]
    D --> E["FastAPI Inference Service<br/>Docker · Calibración Saerens-Elkan"]
    E --> F["Decisión Tricotómica<br/>Aprobar | Zona Gris | Rechazar"]
```

<details>
<summary>Ver diagrama de arquitectura detallado del servicio de inferencia</summary>
<br/>
<img src="04-modelado/figuras/diagrama_arquitectura.png" alt="Arquitectura del servicio de inferencia" width="100%"/>
</details>

---

## Ciclo Completo CRISP-DM

| Fase | Carpeta | Entregable Principal | Estado |
| :--- | :--- | :--- | :---: |
| **1. Comprensión del negocio** | [`01-comprension-negocio-datos/`](01-comprension-negocio-datos/) | Matriz de costos (`FN = S/ 1,800`, `FP = S/ 150`), metas del Charter y marco normativo (Ley 29733 / SBS). | Completa |
| **2. Comprensión de los datos** | [`02-comprension-datos/`](02-comprension-datos/) | EDA relacional de 7 tablas, detección de anomalías (`DAYS_EMPLOYED = 365243`) y patrones MNAR/MAR. | Completa |
| **3. Preparación de los datos** | [`03-preparacion-datos/`](03-preparacion-datos/) | Pipeline reproducible en Parquet, ratios financieros, scores externos y partición 80/20 anti-leakage. | Completa |
| **4. Modelado** | [`04-modelado/`](04-modelado/) | Escalera de 4 modelos, CV 5-Fold, calibración, pruebas estadísticas (`t = 23.80, p < 0.001`) y borrador API. | Completa |
| **5. Evaluación** | [`05-evaluacion/`](05-evaluacion/) | Ablación, política de zona gris OOF, auditoría de sesgos (`DIR`), SHAP y *Model Card*. | Completa |
| **6. Despliegue** | [`06-despliegue/`](06-despliegue/) | Microservicio FastAPI `v1.0`, Docker, 7/7 tests E2E, benchmark de latencia y plan de monitoreo (PSI/DIR). | Completa |

---

## Resultados del Modelado y Política de Decisión

### Comparativa de Modelos (Conjunto de Validación, `n = 61,503`)

| Modelo | ROC-AUC | PR-AUC | KS | Notas |
| :--- | ---: | ---: | ---: | :--- |
| `DummyClassifier` (control) | 0.5000 | 0.0807 | 0.0000 | Referencia sin capacidad discriminativa |
| `LogisticRegression` (baseline) | 0.7682 | 0.2541 | 0.4018 | Pipeline lineal regularizado anti-leakage |
| `XGBoost` (candidato) | 0.7864 | 0.2852 | 0.4361 | GBDT competitivo, mayor costo computacional |
| `LightGBM` (candidato F4, 240 vars) | 0.7887 | 0.2872 | 0.4409 | Mejor discriminación inicial en Fase 4 |
| **`LightGBM` Final (F5, 239 vars)** | **0.7878** | **0.2878** | **0.4379** | **Excluye `NAME_TYPE_SUITE` y agrupa ocupaciones; 805 árboles** |

> En **Validación Cruzada 5-Fold**, el modelo final obtuvo **ROC-AUC = 0.7829 ± 0.0023**, **PR-AUC = 0.2739 ± 0.0071** y **KS = 0.4282 ± 0.0046**.

### Política Tricotómica Sensible a Costos

Para mitigar el costo asimétrico del riesgo crediticio (`FN = S/ 1,800`, `FP = S/ 150`, revisión manual `= S/ 5`), se reemplazó el corte binario (`umbral = 0.455`, costo `S/ 79.62`) por una política tricotómica calibrada *out-of-fold*:

| Zona de Decisión | Rango de Score *raw* | Participación | Acción Operativa |
| :--- | :---: | ---: | :--- |
| **Aprobación Automática** | `p < 0.3584` | **55.17%** | Otorgamiento inmediato sin intervención humana |
| **Zona Gris (Revisión Manual)** | `0.3584 ≤ p ≤ 0.5916` | **25.36%** | Evaluación por analista de riesgos (`α = 0.5`) |
| **Rechazo Automático** | `p > 0.5916` | **19.47%** | Denegación con derecho a explicación (Top-5 SHAP) |

* **Automatización total:** **74.64%** · **Costo esperado por solicitante:** **S/ 59.23** (**−59.24%** vs. aprobar a todos).

### Explicabilidad (SHAP) y Visualizaciones Clave

Los principales impulsores globales del riesgo (`mean |SHAP|`) son `EXT_SOURCE_MEAN` (0.2714), `EXT_SOURCE_PROD` (0.2086), `ORGANIZATION_TYPE` (0.1276), `CREDIT_TO_GOODS_RATIO` (0.1148) y `ANNUITY_TO_CREDIT_RATIO` (0.1100).

| Política Económica de Zona Gris | Explicabilidad Global (SHAP Summary) |
| :---: | :---: |
| ![Política de Zona Gris](05-evaluacion/figuras/F5_03_politica_zona_gris.png) | ![SHAP Summary](05-evaluacion/figuras/F5_07_shap_summary.png) |

---

## Microservicio de Inferencia (`FastAPI` + `Docker`)

El servicio [`services/inference-service/main.py`](services/inference-service/main.py) expone el modelo congelado (`models/modelo_final_lgbm.pkl`) junto a su contrato de inferencia (`models/metadata_inferencia_final.json`).

### Endpoints

| Método | Ruta | Descripción |
| :---: | :--- | :--- |
| `GET` | `/health` | Estado del servicio, versión cargada y aviso de gobernanza. |
| `GET` | `/model/info` | Metadatos certificados, hash SHA-256, umbrales, métricas y variables excluidas. |
| `POST` | `/predict` | Inferencia individual: score *raw*, **PD calibrada (Saerens-Elkan)**, decisión tricotómica y latencia. |
| `POST` | `/predict/batch` | Inferencia vectorizada por lotes (hasta 500 solicitudes por petición). |

### Ejemplo de Solicitud y Respuesta (`POST /predict`)

```json
// Request
{
  "sk_id_curr": 396899,
  "features": {
    "EXT_SOURCE_MEAN": 0.68,
    "CREDIT_TO_GOODS_RATIO": 1.05,
    "ANNUITY_TO_CREDIT_RATIO": 0.045
  }
}
```

```json
// Response (HTTP 200)
{
  "sk_id_curr": 396899,
  "probabilidad_impago": 0.3025,
  "probabilidad_default_calibrada": 0.0367,
  "decision": "APROBAR_AUTOMATICO",
  "requiere_revision_manual": false,
  "umbral_optimo_costo": 0.445,
  "rango_zona_gris": [0.3584, 0.5916],
  "modelo_utilizado": "modelo_final_lgbm.pkl",
  "version_modelo": "fase5-v1.0",
  "latencia_ms": 76.34
}
```

### Validación E2E y Benchmark de Latencia

La suite [`06-despliegue/scripts/test_e2e_inference.py`](06-despliegue/scripts/test_e2e_inference.py) valida **7/7 casos E2E (`PASS`)**: *health check*, metadatos, clasificación en las 3 zonas con perfiles reales, resiliencia ante `100% NaN`, rechazo de PII (`HTTP 422`), inferencia por lotes y auditoría de logs sin PII.

| Escenario | Media | p50 (Mediana) | p95 | p99 | Rendimiento |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `POST /predict` (E2E cliente) | 85.23 ms | 80.73 ms | 105.59 ms | 140.68 ms | ~11.7 req/s |
| `POST /predict` (solo servidor) | 80.22 ms | 76.34 ms | 101.26 ms | 113.81 ms | — |
| `POST /predict/batch` (50 solic.) | 110.62 ms | 105.00 ms | 134.95 ms | — | **2.21 ms / solicitante** |

---

## Gobernanza, Privacidad y Auditoría de Sesgos

* **Privacidad (Ley N.° 29733 — Perú):** opera exclusivamente sobre `sk_id_curr` seudonimizado. Un validador Pydantic v2 **bloquea con `HTTP 422`** cualquier payload con PII (`dni`, `nombre`, `email`, `telefono`, `direccion`, `ruc`, etc.) y garantiza `0` registros de PII en logs.
* **Exclusión de atributos protegidos:** se excluyen `CODE_GENDER`, `NAME_EDUCATION_TYPE`, `NAME_FAMILY_STATUS` y `NAME_TYPE_SUITE` del entrenamiento e inferencia.
* **Auditoría de equidad (*Regla de los Cuatro Quintos*, `DIR ≥ 0.80`):**
  * **Género:** `DIR = 0.8283` (**PASS**).
  * **Educación (`0.6608`), Estado civil (`0.7559`), Edad (`0.6060`), Rating regional (`0.5621`), Ocupación (`0.3069`):** **FAIL**.
* **Veredicto transparente (*Model Card*):** el modelo es técnicamente sólido y reproducible, pero **no está aprobado para producción real** sin una iteración de mitigación de sesgos sobre *proxies* socioeconómicos (`ORGANIZATION_TYPE`, `REGION_RATING_CLIENT`), validación *out-of-time* y revisión de Riesgos y Legal. El plan de monitoreo continuo (PSI, Brier Score, Zona Gris y DIR) está documentado en [`06-despliegue/docs/plan_monitoreo_mantenimiento.md`](06-despliegue/docs/plan_monitoreo_mantenimiento.md).

---

## Stack Tecnológico

* **Datos y ML:** Python 3.11, Pandas, NumPy, PyArrow (Parquet), Scikit-Learn, LightGBM, XGBoost, SciPy.
* **Optimización y Explicabilidad:** Optuna, SHAP, calibración bayesiana Saerens-Elkan.
* **Serving y MLOps:** FastAPI, Uvicorn, Pydantic v2, Docker, Docker Compose (contenedor no-root, volumen `:ro`, `HEALTHCHECK`), despliegue en **Render** (`render.yaml`).
* **Frontend Demo:** React 18, TypeScript, Vite, Tailwind CSS, Lucide Icons (listo para **Vercel** en `frontend/`).
* **Visualización y Reportes:** Matplotlib, Seaborn, Jupyter, ReportLab.

---

## Inicio Rápido y Reproducibilidad

### 1. Levantar la API con Docker Compose (recomendado)

```bash
docker compose up --build
```

* Documentación interactiva OpenAPI (Swagger): `http://localhost:8000/docs`
* Health check: `http://localhost:8000/health`

### 2. Levantar la Interfaz Web Interactiva (local o Vercel)

```bash
cd frontend
npm install
npm run dev
```

* Abre `http://localhost:5173` (consume la API en `VITE_API_URL`, por defecto `http://localhost:8000`).
* Incluye perfiles de prueba en 1 clic (*Bajo Riesgo*, *Zona Gris*, *Alto Riesgo* y *Prueba PII Ley 29733*) y controles interactivos para las variables Top SHAP.
* **Despliegue en la nube (Render + Vercel):** ver guía completa en [`06-despliegue/docs/guia_despliegue_render_vercel.md`](06-despliegue/docs/guia_despliegue_render_vercel.md).

### 3. Ejecutar Pruebas E2E y Benchmark de Latencia

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt

.\.venv\Scripts\python.exe 06-despliegue\scripts\test_e2e_inference.py
```

### 4. Reproducir el Pipeline Completo de Datos, Modelado y Evaluación

<details>
<summary>Ver comandos paso a paso (Fases 3, 4 y 5)</summary>

```powershell
# Fase 3: preparación de datos (requiere CSVs de Kaggle Home Credit en data/raw/)
.\.venv\Scripts\python.exe 03-preparacion-datos\scripts\build_dataset.py
.\.venv\Scripts\python.exe 03-preparacion-datos\scripts\split_dataset.py

# Fase 4: modelado, CV 5-Fold y pruebas de significancia
.\.venv\Scripts\python.exe 04-modelado\scripts\train_baseline.py
.\.venv\Scripts\python.exe 04-modelado\scripts\train_gbdt.py
.\.venv\Scripts\python.exe 04-modelado\scripts\cross_validation.py
.\.venv\Scripts\python.exe 04-modelado\scripts\evaluate_statistical_tests.py
.\.venv\Scripts\python.exe 04-modelado\scripts\generate_figures.py

# Fase 5: ablación, optimización, zona gris, equidad, SHAP y artefactos finales
.\.venv\Scripts\python.exe -B 05-evaluacion\scripts\run_ablation.py
.\.venv\Scripts\python.exe -B 05-evaluacion\scripts\run_optimization.py
.\.venv\Scripts\python.exe -B 05-evaluacion\scripts\run_threshold_policy.py
.\.venv\Scripts\python.exe -B 05-evaluacion\scripts\run_fairness_audit.py
.\.venv\Scripts\python.exe -B 05-evaluacion\scripts\run_shap.py
.\.venv\Scripts\python.exe -B 05-evaluacion\scripts\build_final_metadata.py
.\.venv\Scripts\python.exe -B 05-evaluacion\scripts\build_deliverables_fase5.py
```
</details>

---

## Estructura del Repositorio

```text
├── 01-comprension-negocio-datos/   # Charter, matriz de costos y alineamiento normativo
├── 02-comprension-datos/           # EDA de 7 tablas relacionales y calidad de datos
├── 03-preparacion-datos/           # Scripts ETL, ingeniería de features y split 80/20
├── 04-modelado/                    # Baseline, GBDT, CV 5-Fold, tests estadísticos y figuras
├── 05-evaluacion/                  # Ablación, zona gris, auditoría de sesgos, SHAP y Model Card
├── 06-despliegue/                  # Informe de despliegue, plan de monitoreo y pruebas E2E
├── frontend/                       # Demo interactiva (React + Vite + Tailwind, lista para Vercel)
├── models/                         # Modelo final (modelo_final_lgbm.pkl) y metadata JSON
├── services/inference-service/     # Microservicio FastAPI + Dockerfile (listo para Render)
├── utils/                          # Métricas personalizadas y optimización de memoria
├── docker-compose.yml              # Orquestación local reproducible
├── render.yaml                     # Blueprint de despliegue Docker en Render
└── requirements-dev.txt            # Dependencias del entorno de desarrollo
```

---

## Documentación y Artefactos Clave

* [`05-evaluacion/docs/model_card.md`](05-evaluacion/docs/model_card.md) — *Model Card* formal de auditoría y riesgos.
* [`05-evaluacion/docs/05-EVALUACION.pdf`](05-evaluacion/docs/05-EVALUACION.pdf) — Informe técnico completo de evaluación, equidad y SHAP.
* [`06-despliegue/docs/06_informe_despliegue.md`](06-despliegue/docs/06_informe_despliegue.md) — Informe de despliegue, resultados E2E y cierre CRISP-DM.
* [`06-despliegue/docs/plan_monitoreo_mantenimiento.md`](06-despliegue/docs/plan_monitoreo_mantenimiento.md) — Matriz de KPIs de producción (PSI, Brier, Zona Gris, DIR) y política de reentrenamiento.
* [`models/metadata_inferencia_final.json`](models/metadata_inferencia_final.json) — Contrato de inferencia certificado (`SHA-256`).

---

## Contexto Académico y Equipo

Proyecto desarrollado en la **Universidad Nacional Mayor de San Marcos (UNMSM)** — Facultad de Ingeniería de Sistemas e Informática (Escuela Profesional de Ingeniería de Software), curso de *Minería de Datos* (Docente: Pedro Martín Lezama Gonzales).

**Equipo (Grupo 12):** Sebastian Joaquin Chicata Serrato · Gabriel Sonny De la Cruz Aguilar · Ashley Elizabeth Bayona Vera · Diego Martin Arevalo Mauricio · David Sebastian Piñarreta Rojas.
