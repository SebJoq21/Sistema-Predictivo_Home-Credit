# Model Card — Sistema Predictivo de Riesgo Crediticio (Home Credit)

**Versión:** 1.0 (Fase 5 — Evaluación)  
**Fecha:** 30/11/2026  
**Equipo:** Grupo 12 — UNMSM, Ingeniería de Software  
**Artefacto:** `models/modelo_final_lgbm.pkl`  
**Hash SHA256:** `d10c630338f949a16d482fca884cc4e5ee9bdc240102ea5bbe7d58c87693c9cd`  
**Estado:** Prototipo académico — **no aprobado para producción sin mitigación de sesgos y revisión legal**

---

## 1. Información del modelo

| Elemento | Detalle |
| :--- | :--- |
| Tipo | Clasificación binaria supervisada |
| Algoritmo | LightGBM (`LGBMClassifier`) |
| Objetivo | Estimar `P(TARGET=1)` = probabilidad de incumplimiento |
| Features | 239 |
| Configuración | `occupation_agrupada`: sin `NAME_TYPE_SUITE`; `OCCUPATION_TYPE` agrupada en `OCCUPATION_GROUP` |
| Árboles | 805 |
| Pesos de clase | `scale_pos_weight = 11.3871` |
| Entrenamiento | `train.parquet` (246,008 solicitudes) |
| Evaluación | `val.parquet` (61,503 solicitudes) |
| Umbral operativo | 0.445 raw; 0.0675 PD calibrada |
| Zona gris | [0.3584, 0.5916] |

---

## 2. Uso previsto

**Uso previsto:**
- Apoyo a la originación crediticia en un prototipo académico.
- Priorización de solicitudes para aprobación automática, revisión manual o rechazo automático.
- Análisis de riesgo y explicabilidad para el equipo de Riesgos.

**Uso fuera de alcance:**
- Decisión automática única sin revisión humana en casos grises.
- Producción real sin aprobación de Riesgos, Cumplimiento y Legal.
- Otros productos, regiones o poblaciones no representadas en Home Credit 2018.
- Uso para precios, provisiones o decisiones regulatorias sin calibración específica.
- Uso con datos personales identificables; solo se admite `SK_ID_CURR` seudonimizado.

---

## 3. Datos

| Elemento | Detalle |
| :--- | :--- |
| Fuente | Home Credit Default Risk (Kaggle, 2018) |
| Población | Solicitantes de crédito de Home Credit |
| Tablas | `application_train` + 6 tablas relacionales agregadas por cliente |
| Variables excluidas | `CODE_GENDER`, `NAME_EDUCATION_TYPE`, `NAME_FAMILY_STATUS`, `NAME_TYPE_SUITE` |
| Variables proxy auditadas | `ORGANIZATION_TYPE`, `OCCUPATION_GROUP`, `NAME_INCOME_TYPE`, `REGION_RATING_CLIENT`, `EXT_SOURCE_*`, `DAYS_BIRTH`/`EDAD_ANIOS` |
| Periodo | Datos históricos de 2018; no hay validación temporal fuera de muestra |
| PII | El dataset público no incluye nombres ni contactos; el pipeline usa solo `SK_ID_CURR` |

**Limitaciones de datos:**
- Sesgo de selección propio de una cartera de crédito.
- No hay *reject inference*: solo se observan resultados de solicitudes aprobadas.
- Los datos son históricos y pueden no representar el comportamiento futuro.
- Las variables de buró externo (`EXT_SOURCE_*`) pueden heredar sesgos de sus fuentes.

---

## 4. Rendimiento

### 4.1 Validación cruzada 5-Fold

| Métrica | Media | Desv. estándar |
| :--- | ---: | ---: |
| ROC-AUC | 0.78288 | 0.00227 |
| PR-AUC | 0.27389 | 0.00714 |
| KS | 0.42822 | 0.00464 |
| Costo por solicitante | S/ 80.99 | — |

### 4.2 Hold-out

| Umbral | ROC-AUC | PR-AUC | KS | MCC | Costo S/ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.500 | 0.78784 | 0.28784 | 0.43786 | 0.26082 | 80.91 |
| 0.455 | 0.78784 | 0.28784 | 0.43786 | 0.25311 | **79.62** |

### 4.3 Política tricotómica

| Indicador | Valor |
| :--- | ---: |
| Aprobación automática | 55.17% |
| Zona gris | 25.36% |
| Rechazo automático | 19.47% |
| Automatización total | 74.64% |
| Costo por solicitante (α=0.5) | S/ 59.23 |
| Reducción vs. aprobar a todos | 59.24% |

---

## 5. Rendimiento por subgrupo y equidad

| Atributo | DIR | IC 95% | Dictamen |
| :--- | ---: | :--- | :---: |
| Género | 0.8283 | [0.8151, 0.8413] | PASS |
| Educación | 0.6608 | [0.6053, 0.7153] | FAIL |
| Estado civil | 0.7559 | [0.7329, 0.7798] | FAIL |
| Edad (≤30 vs >30) | 0.6060 | [0.5887, 0.6231] | FAIL |
| Rating regional | 0.5621 | [0.5466, 0.5792] | FAIL |
| Ocupación | 0.3069 | [0.2398, 0.3575] | FAIL |
| Tipo de ingreso | 0.6978 | [0.6865, 0.7079] | FAIL |

**Veredicto de equidad:** el modelo cumple paridad de género, pero **no cumple la regla de cuatro quintos (DIR ≥ 0.80)** en educación, edad, estado civil, región, ocupación e ingreso. No se declara equidad global.

**Riesgo residual:** las brechas pueden reflejar diferencias reales de riesgo, pero también proxies socioeconómicos. `ORGANIZATION_TYPE` (gain 7.44%, Cramér's V 0.3208 con género) y `OCCUPATION_GROUP` son los proxies de mayor riesgo. Se requiere mitigación y revisión legal antes de producción.

---

## 6. Explicabilidad

| Ranking | Variable | Mean abs SHAP |
| ---: | :--- | ---: |
| 1 | EXT_SOURCE_MEAN | 0.2714 |
| 2 | EXT_SOURCE_PROD | 0.2086 |
| 3 | ORGANIZATION_TYPE | 0.1276 |
| 4 | CREDIT_TO_GOODS_RATIO | 0.1148 |
| 5 | ANNUITY_TO_CREDIT_RATIO | 0.1100 |

Los scores externos y los ratios financieros dominan la explicación. `ORGANIZATION_TYPE` aparece en el Top-3 de casi todos los perfiles y es un proxy sensible. Las explicaciones locales están en `shap_report.pdf`.

---

## 7. Limitaciones y riesgos

1. **Sesgo de selección:** solo se observan solicitudes aprobadas.
2. **Validez temporal:** datos de 2018; no hay validación out-of-time.
3. **Equidad:** DIR < 0.80 en la mayoría de atributos; riesgo de impacto dispar.
4. **Proxies:** `ORGANIZATION_TYPE`, `OCCUPATION_GROUP`, `NAME_INCOME_TYPE`, `REGION_RATING_CLIENT` y `EXT_SOURCE_*`.
5. **Calibración:** los scores raw no son PD; usar calibración Saerens-Elkan para reportes.
6. **Costo:** los supuestos FN=S/1,800, FP=S/150 y revisión S/5 son hipotéticos.
7. **Revisión manual:** el escenario base asume α=0.5; el beneficio real depende de la calidad de la revisión.
8. **Automatización:** 74.64%, ligeramente por debajo del 75% meta.
9. **Datos faltantes:** el modelo maneja NaN nativo, pero la ausencia puede ser informativa y estar correlacionada con vulnerabilidad.

---

## 8. Consideraciones éticas y legales

- **Ley N.° 29733:** no se usan nombres, DNI, dirección ni teléfono. Solo `SK_ID_CURR` seudonimizado.
- **Normativa SBS:** se requiere explicabilidad, auditoría de sesgos y revisión humana.
- **Derecho a explicación:** el rechazo automático debe poder explicarse con los Top-5 factores SHAP.
- **Revisión humana:** la zona gris debe ser atendida por analistas capacitados.
- **No discriminación:** el modelo no debe usarse para denegar créditos por género, educación, estado civil, edad o región sin justificación objetiva y evaluación legal.
- **Producción:** requiere aprobación de Riesgos, Cumplimiento y Legal, además de monitoreo continuo.

---

## 9. Monitoreo y reentrenamiento

| Indicador | Frecuencia | Umbral de alerta |
| :--- | :--- | :--- |
| ROC-AUC | Mensual | caída > 0.03 |
| PR-AUC | Mensual | caída > 0.05 |
| KS | Mensual | caída > 0.05 |
| Brier Score | Mensual | aumento > 0.02 |
| PSI de features | Mensual | PSI > 0.20 |
| Tasa de zona gris | Semanal | desviación > 3 pp del 25% |
| DIR por grupo | Trimestral | DIR < 0.80 |
| Tasa de aprobación por grupo | Trimestral | cambio > 5 pp |
| Reclamos/apelaciones | Mensual | aumento significativo |

**Disparadores de reentrenamiento:**
- Cambio de prevalencia > 2 pp.
- Cambio de costo FN/FP > 20%.
- Deriva de calibración.
- Nuevo periodo de datos o cambio regulatorio.

---

## 10. Recomendaciones

1. No desplegar en producción sin mitigación de sesgos y aprobación legal.
2. Evaluar la exclusión o transformación de `ORGANIZATION_TYPE`, `NAME_INCOME_TYPE` y `REGION_RATING_CLIENT`.
3. Revisar si `DAYS_BIRTH`/`EDAD_ANIOS` debe anonimizarse por rangos.
4. Implementar monitoreo de DIR y calibración por grupo.
5. Validar con datos temporales fuera de muestra.
6. Documentar las decisiones de la zona gris y permitir apelaciones.
7. Recalibrar el umbral si cambian los costos o la prevalencia.

---

## 11. Contacto

**Grupo 12 — UNMSM**  
- Sebastian Joaquin Chicata Serrato (gerente de proyecto)  
- Gabriel Sonny De la Cruz Aguilar (ciencia de datos)  
- Ashley Elizabeth Bayona Vera (riesgos y cumplimiento)  
- Diego Martin Arevalo Mauricio (TI)  
- David Sebastian Piñarreta Rojas (backend/DevOps)

**Docente:** Pedro Martín Lezama Gonzales  
**Curso:** Minería de Datos
