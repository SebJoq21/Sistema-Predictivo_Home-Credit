# Justificación del Umbral de Decisión — Fase 5

**Proyecto:** Sistema Predictivo de Riesgo Crediticio — Grupo 12  
**Modelo:** `models/modelo_final_lgbm.pkl`  
**Artefacto:** `salida_fase5/umbral_decision.json`

---

## 1. Matriz de costos del Business Case

| Error | Descripción | Costo |
| :--- | :--- | ---: |
| Falso Negativo (FN) | Moroso aprobado | S/ 1,800 (S/ 3,000 × 60% LGD) |
| Falso Positivo (FP) | Buen pagador rechazado | S/ 150 (margen perdido) |
| Revisión manual | Caso derivado a zona gris | S/ 5 (0.5 h × S/ 10/h) |

El costo esperado de una política es:

`Costo = FN × 1,800 + FP × 150 + N_gris × 5`

con un ajuste por la fracción de errores que la revisión manual logra corregir.

---

## 2. Umbral económico teórico

Si el score fuera una probabilidad calibrada de default, la indiferencia entre aprobar y rechazar ocurre cuando:

`p × 1,800 = (1 - p) × 150`

`p* = 150 / (1,800 + 150) = 0.0769`

Es decir, el umbral económico en PD calibrada es **0.0769**.

---

## 3. Umbral empírico OOF

El modelo usa `scale_pos_weight = 11.3871`, por lo que sus scores raw no son probabilidades. Se generaron predicciones out-of-fold (OOF) con 5 folds sobre `train.parquet` y se minimizó el costo esperado:

| Elemento | Valor |
| :--- | ---: |
| Umbral OOF raw óptimo | **0.445** |
| Costo OOF por solicitante | **S/ 81.25** |
| Aprobación automática en el umbral | 66.45% |
| ROC-AUC OOF | 0.78273 |
| PR-AUC OOF | 0.27335 |
| KS OOF | 0.42622 |

Al calibrar los scores con Saerens-Elkan (`weight = 11.3871`), el umbral óptimo en PD calibrada es **0.0675**, cercano al valor teórico de 0.0769. La diferencia se explica por la calibración empírica y la distribución de scores.

---

## 4. Confirmación en validación

| Umbral | Costo por solicitante | MCC | Recall | Precision |
| ---: | ---: | ---: | ---: | ---: |
| 0.500 | S/ 80.91 | 0.26082 | 0.67734 | 0.19424 |
| 0.455 | **S/ 79.62** | 0.25311 | 0.73212 | 0.17889 |
| 0.445 | S/ 79.74 | 0.25014 | 0.74240 | 0.17525 |

El umbral 0.445–0.455 es una meseta estable. Se adopta **0.445 raw** como umbral operativo preliminar y **0.0675 PD calibrada** para reportes regulatorios. La política de zona gris se construye alrededor de este umbral.

---

## 5. Curva de costo

![Curva de costo esperado vs umbral.](../figuras/F5_02_curva_costo_umbral.png)

La curva muestra un mínimo amplio entre 0.42 y 0.48. Esto reduce la sensibilidad a pequeñas variaciones del umbral y facilita el monitoreo operativo.

---

## 6. Decisión

1. **Umbral operativo:** score raw ≥ 0.445 indica riesgo alto; score raw < 0.445 indica riesgo bajo.
2. **Reporte regulatorio:** usar PD calibrada; el umbral equivalente es 0.0675.
3. **Zona gris:** [0.3584, 0.5916] para revisión manual (ver `reglas_zona_gris.docx`).
4. **Monitoreo:** recalcular el umbral si cambia la prevalencia, el costo FN/FP o la calibración.
5. **Limitación:** el umbral se eligió sobre OOF; la confirmación en `val` es satisfactoria, pero no sustituye una validación temporal futura.
