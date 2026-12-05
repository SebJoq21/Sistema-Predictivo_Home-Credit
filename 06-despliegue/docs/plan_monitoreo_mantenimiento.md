# Plan de Monitoreo, Mantenimiento y Gobernanza — Fase 6 (CRISP-DM)

**Proyecto:** Sistema Predictivo de Riesgo Crediticio — Home Credit (Grupo 12)  
**Modelo vigilado:** `models/modelo_final_lgbm.pkl` (`fase5-v1.0`, LightGBM, 239 variables, 805 árboles)  
**Estado de gobernanza:** **Prototipo académico** — no aprobado para producción real sin mitigación de sesgos y revisión legal.

---

## 1. Matriz de Indicadores de Monitoreo (KPIs y Umbrales de Alerta)

| Dimensión | Métrica / Indicador | Línea Base (Fase 5 Val) | Frecuencia | Alerta Amarilla (Revisar) | Alerta Roja (Acción / Reentrenar) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Deriva de Datos (Data Drift)** | PSI (*Population Stability Index*) en Top-5 variables (`EXT_SOURCE_MEAN`, `EXT_SOURCE_PROD`, `ORGANIZATION_TYPE`, `CREDIT_TO_GOODS_RATIO`, `ANNUITY_TO_CREDIT_RATIO`) | $0.00$ | Mensual | $0.10 \le \text{PSI} < 0.25$ | $\text{PSI} \ge 0.25$ |
| **Deriva de Scores** | PSI de la distribución de `probabilidad_impago` (*raw*) | $0.00$ | Semanal | $0.10 \le \text{PSI} < 0.20$ | $\text{PSI} \ge 0.20$ |
| **Calibración** | Brier Score calibrado (Saerens-Elkan) y brecha $\lvert \overline{PD}_{\text{cal}} - \text{Mora Real} \rvert$ | $0.06596$ / $8.07\%$ | Trimestral *(con madurez de cartera)* | $\Delta \text{Mora} > 1.5\text{ pp}$ | $\Delta \text{Mora} > 3.0\text{ pp}$ o $\text{Brier} > 0.080$ |
| **Discriminación** | `ROC-AUC` y estadístico `KS` sobre cosechas maduras | $0.78784$ / $0.43786$ | Trimestral | $\text{AUC} < 0.76$ o $\text{KS} < 0.40$ | $\text{AUC} < 0.75$ *(incumple Charter)* |
| **Operación — Zona Gris** | Porcentaje de solicitudes derivadas a revisión manual (`[0.3584, 0.5916]`) | $25.36\%$ | Semanal | $< 20\%$ o $> 30\%$ | $< 15\%$ o $> 35\%$ *(satura analistas)* |
| **Equidad (Fairness)** | *Disparate Impact Ratio* (`DIR`) en Género, Educación, Edad y Región | Género $0.8283$; otros $< 0.80$ | Mensual | Caída $> 0.05$ en `DIR` de Género | `DIR` Género $< 0.80$ |
| **Desempeño del Servicio** | Latencia p95 en `/predict` y tasa de errores HTTP 5xx | p95 $= 105.59\text{ ms}$ | Continua | p95 $> 250\text{ ms}$ o 5xx $> 0.5\%$ | p95 $> 500\text{ ms}$ o 5xx $> 1\%$ |
| **Privacidad (Ley N.° 29733)** | Intentos de envío de PII rechazados (`HTTP 422`) y auditoría de logs | $0$ PII en logs | Semanal | Incremento anómalo de `422` | Cualquier registro de PII en logs *(incidente crítico)* |

---

## 2. Política de Mantenimiento y Reentrenamiento

1. **Reentrenamiento programado:** semestral o anual con nuevas cosechas de crédito que incorporen comportamiento macroeconómico actualizado (los datos actuales corresponden a 2018 y carecen de validación temporal).
2. **Reentrenamiento por disparador (*trigger*):** inmediato ante cualquier **Alerta Roja** sostenida durante dos ventanas consecutivas en PSI, calibración, discriminación (`ROC-AUC < 0.75`) o deterioro de `DIR`.
3. **Recalibración sin reentrenar:** si el ordenamiento (`ROC-AUC` / `KS`) se mantiene estable pero la tasa base de mora cambia, se debe recalcular el factor de ponderación de Saerens-Elkan o ajustar un calibrador isotónico/Platt sobre OOF antes de modificar el modelo base.
4. **Control de versiones:** todo artefacto debe actualizarse en conjunto (`modelo_final_lgbm.pkl` + `metadata_inferencia_final.json` con `model_hash_sha256` verificado) y superar la suite E2E (`06-despliegue/scripts/test_e2e_inference.py`) antes de desplegarse.

---

## 3. Hoja de Ruta Obligatoria Previa a Producción Real

De acuerdo con la *Model Card* (`05-evaluacion/docs/model_card.md`) y `handoff_fase6.json`, el paso de **prototipo académico** a **producción real** requiere completar previamente:

1. **Mitigación de sesgos en proxies:** evaluar formalmente la exclusión o transformación de `ORGANIZATION_TYPE` (Cramér's V $= 0.3208$ con género, $7.44\%$ de ganancia) y `REGION_RATING_CLIENT` (`DIR = 0.5621`), así como técnicas de post-procesamiento de umbrales o *fairness constraints*.
2. **Validación temporal (*Out-of-Time*):** evaluar estabilidad sobre cosechas recientes para descartar *concept drift* respecto a 2018.
3. **Revisión legal y de cumplimiento SBS:** aprobación formal del comité de riesgos y oficial de protección de datos personales (Ley N.° 29733 y Resolución SBS N.° 3780-2011).
