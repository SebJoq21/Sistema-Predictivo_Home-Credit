# Reporte de Evaluación Analítica — Fase 5

**Proyecto:** Sistema Predictivo de Riesgo Crediticio (Home Credit Default Risk) — Grupo 12  
**Fase CRISP-DM:** Fase 5 — Evaluación  
**Modelo evaluado:** `models/modelo_final_lgbm.pkl` (LightGBM, 239 features, 805 árboles)  
**Conjunto de evaluación:** `data/processed/val.parquet` (61,503 solicitudes, 4,965 morosos, 8.07%)

---

## 1. Resumen ejecutivo

El modelo final de Fase 5 mantiene el desempeño del candidato de Fase 4 y mejora su gobernanza al eliminar `NAME_TYPE_SUITE` y agrupar `OCCUPATION_TYPE` en seis macro-categorías. En validación hold-out alcanza:

| Métrica | Valor |
| :--- | ---: |
| ROC-AUC | **0.78784** |
| PR-AUC | **0.28784** |
| KS | **0.43786** |
| MCC (umbral 0.455) | **0.25311** |
| Costo por solicitante (umbral 0.455) | **S/ 79.62** |
| Reducción de costo vs. aprobar a todos | **45.21%** |

El modelo cumple los criterios técnicos del *Project Charter*: ROC-AUC ≥ 0.75, KS ≥ 0.40 y reducción de costo ≥ 30%. La equidad no se cumple en educación, edad, estado civil, región y ocupación; este hallazgo se documenta en `reporte_auditoria_sesgos.pdf` y en la model card.

---

## 2. Modelo final y configuración

| Elemento | Detalle |
| :--- | :--- |
| Algoritmo | LightGBM (`LGBMClassifier`) |
| Features | 239 |
| Configuración de gobernanza | `occupation_agrupada`: sin `NAME_TYPE_SUITE`; `OCCUPATION_TYPE` reemplazada por `OCCUPATION_GROUP` |
| Árboles finales | 805 (media de `best_iteration` de la CV × 1.05) |
| Pesos de clase | `scale_pos_weight = 11.3871` |
| Early stopping | Solo dentro de cada fold de CV; el refit final no usa `val` |
| Umbral operativo | 0.445 raw (OOF); 0.0675 PD calibrada |
| Zona gris | [0.3584, 0.5916] |

La configuración se eligió con una ablación de siete escenarios. La tabla completa está en `salida_fase5/tablas/ablacion_gobernanza_fase5.csv`. La opción `occupation_agrupada` fue la mejor alternativa que cumple la política de gobernanza sin sacrificar desempeño relevante.

---

## 3. Validación cruzada de 5 pliegues

| Fold | ROC-AUC | PR-AUC | KS | Mejor iteración | Costo S/ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.78045 | 0.27173 | 0.42970 | 755 | 80.78 |
| 2 | 0.78111 | 0.26474 | 0.42565 | 769 | 81.49 |
| 3 | 0.78454 | 0.28383 | 0.42831 | 846 | 81.01 |
| 4 | 0.78583 | 0.27737 | 0.43491 | 692 | 79.98 |
| 5 | 0.78245 | 0.27179 | 0.42253 | 773 | 81.68 |
| **Media** | **0.78288** | **0.27389** | **0.42822** | **767** | **80.99** |
| **Desv. estándar** | **0.00227** | **0.00714** | **0.00464** | — | — |

La desviación estándar de ROC-AUC (0.00227) es inferior al umbral de estabilidad de 0.005. El modelo es estable entre pliegues.

---

## 4. Evaluación hold-out

### 4.1 Umbral estándar 0.50

| Métrica | Valor |
| :--- | ---: |
| ROC-AUC | 0.78784 |
| PR-AUC | 0.28784 |
| KS | 0.43786 |
| Accuracy | 0.74712 |
| Precision | 0.19424 |
| Recall | 0.67734 |
| F1 | 0.30190 |
| MCC | 0.26082 |
| TN / FP / FN / TP | 42,587 / 13,951 / 1,602 / 3,363 |
| Costo por solicitante | S/ 80.91 |

### 4.2 Umbral óptimo por costo 0.455

| Métrica | Valor |
| :--- | ---: |
| ROC-AUC | 0.78784 |
| PR-AUC | 0.28784 |
| KS | 0.43786 |
| Accuracy | 0.70709 |
| Precision | 0.17889 |
| Recall | 0.73212 |
| F1 | 0.28752 |
| MCC | 0.25311 |
| TN / FP / FN / TP | 39,853 / 16,685 / 1,330 / 3,635 |
| Costo total | S/ 4,896,750 |
| Costo por solicitante | **S/ 79.62** |

![Matriz de confusión del modelo final en el umbral óptimo por costo.](../figuras/F5_01_matriz_confusion.png)

---

## 5. Comparación con el candidato de Fase 4

| Modelo | Features | ROC-AUC | PR-AUC | KS | Costo S/ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Candidato v1 (Fase 4) | 240 | 0.78865 | 0.28720 | 0.44086 | 79.33 |
| Final Fase 5 (occupation_agrupada) | 239 | 0.78784 | 0.28784 | 0.43786 | 79.62 |

La diferencia es mínima: −0.00081 ROC-AUC, +0.00064 PR-AUC, −0.00300 KS y +S/0.29 por solicitud. El modelo final es prácticamente equivalente en desempeño y superior en gobernanza. Se prioriza la configuración final por cumplir la política de variables sensibles.

---

## 6. Cumplimiento de criterios

| Criterio | Meta | Resultado | Dictamen |
| :--- | :--- | :--- | :---: |
| ROC-AUC val | ≥ 0.75 | 0.78784 | PASS |
| ROC-AUC salida | ≥ 0.70 | 0.78784 | PASS |
| KS val | ≥ 0.40 | 0.43786 | PASS |
| PR-AUC | > 0.0807 | 0.28784 | PASS |
| MCC | > 0.20 | 0.25311 | PASS |
| Reducción de costo | ≥ 30% | 45.21% | PASS |
| Automatización | ≥ 75% | 74.64% | Borderline |
| DIR género | ≥ 0.80 | 0.8283 | PASS |
| DIR educación | ≥ 0.80 | 0.6608 | FAIL |
| DIR edad | ≥ 0.80 | 0.6060 | FAIL |

El detalle de equidad se encuentra en `reporte_auditoria_sesgos.pdf`.

---

## 7. Conclusión

El modelo final es técnicamente sólido, estable y cumple las metas de discriminación y costo. La política de zona gris permite reducir el costo esperado por solicitante a S/ 59.23 bajo el escenario base de revisión manual, con una automatización de 74.64% (≈75%). La limitación principal es la equidad: la paridad de aprobación no alcanza 0.80 en educación, edad, estado civil, región, ocupación e ingreso. El modelo se considera un **prototipo académico** y no debe usarse en producción sin mitigación de sesgos y revisión legal.
