# Fase 5: Evaluación (CRISP-DM) — Informe Completo

**Universidad Nacional Mayor de San Marcos** — Facultad de Ingeniería de Sistemas e Informática  
**Asignatura:** Minería de Datos — **Docente:** Pedro Martín Lezama Gonzales — **Grupo 12**  
**Integrantes:** Gabriel Sonny De la Cruz Aguilar · Diego Martin Arevalo Mauricio · Sebastian Joaquin Chicata Serrato · David Sebastian Piñarreta Rojas · Ashley Elizabeth Bayona Vera

---

## 1. Introducción y alcance

La Fase 5 de CRISP-DM evalúa si el conocimiento extraído por el modelo cumple los objetivos del negocio, revisa el proceso y decide los siguientes pasos. No es una repetición de las métricas de Fase 4: congela el modelo final, define la política de decisión, audita la equidad, explica el modelo con SHAP y emite la model card.

**Insumos:**
- `data/processed/train.parquet`: 246,008 solicitudes, 240 features autorizadas.
- `data/processed/val.parquet`: 61,503 solicitudes, 8.07% de mora.
- `models/modelo_candidato_lgbm.pkl` (candidato v1, Fase 4).
- `03-preparacion-datos/lista_features_final.csv`.
- `01-comprension-negocio-datos/lista_variables_sensibles.csv`.
- `04-modelado/ANEXO_CIERRE_FASE4.md`.

**Modelo final:** LightGBM, 239 features, 805 árboles, configuración `occupation_agrupada`.

---

## 2. Decisiones de gobernanza

La Fase 4 dejó documentadas tres excepciones: `NAME_TYPE_SUITE`, `OCCUPATION_TYPE` y `REGION_RATING_CLIENT`. En Fase 5 se evaluaron siete escenarios de ablación:

| Escenario | Features | ROC-AUC | Costo S/ | DIR educación |
| :--- | ---: | ---: | ---: | ---: |
| Base 240 | 240 | 0.78777 | 79.37 | 0.7422 |
| Sin `NAME_TYPE_SUITE` | 239 | 0.78619 | 80.29 | 0.7477 |
| Sin `OCCUPATION_TYPE` | 239 | 0.78571 | 80.62 | 0.7792 |
| Sin ambas | 238 | 0.78601 | 79.98 | 0.7577 |
| `OCCUPATION_GROUP` agrupada | 239 | 0.78632 | 79.81 | 0.7514 |
| Sin ambas + región | 236 | 0.78590 | 80.00 | 0.7623 |
| Agrupada + sin región | 237 | 0.78592 | 80.27 | 0.7289 |

**Decisión:** usar `occupation_agrupada` (239 features): se elimina `NAME_TYPE_SUITE` y se reemplaza `OCCUPATION_TYPE` por seis macro-grupos. Mantiene el AUC dentro de 0.0015 del mejor escenario, mejora la gobernanza y conserva señal ocupacional. `REGION_RATING_CLIENT` se mantiene, pero se documenta como proxy de alto riesgo.

---

## 3. Modelo final y validación

### 3.1 Configuración

| Elemento | Detalle |
| :--- | :--- |
| Algoritmo | LightGBM |
| Features | 239 |
| Árboles | 805 |
| `scale_pos_weight` | 11.3871 |
| Early stopping | Solo en CV; refit final sin `val` |
| Umbral raw | 0.445 |
| PD calibrada | 0.0675 |
| Zona gris | [0.3584, 0.5916] |

### 3.2 Validación cruzada 5-Fold

| Métrica | Media | Desv. estándar |
| :--- | ---: | ---: |
| ROC-AUC | 0.78288 | 0.00227 |
| PR-AUC | 0.27389 | 0.00714 |
| KS | 0.42822 | 0.00464 |
| Costo por solicitante | S/ 80.99 | — |

### 3.3 Hold-out

| Métrica | Umbral 0.50 | Umbral 0.455 |
| :--- | ---: | ---: |
| ROC-AUC | 0.78784 | 0.78784 |
| PR-AUC | 0.28784 | 0.28784 |
| KS | 0.43786 | 0.43786 |
| MCC | 0.26082 | 0.25311 |
| Recall | 0.67734 | 0.73212 |
| Precision | 0.19424 | 0.17889 |
| Costo S/ | 80.91 | **79.62** |

![Matriz de confusión del modelo final.](../figuras/F5_01_matriz_confusion.png)

El modelo final es prácticamente equivalente al candidato v1 (ROC-AUC −0.00081, PR-AUC +0.00064, costo +S/0.29) y superior en gobernanza.

---

## 4. Umbral económico y zona gris

El umbral teórico en PD calibrada es `150/(1800+150)=0.0769`. El umbral OOF raw es 0.445 y el calibrado 0.0675. La curva de costo muestra una meseta estable entre 0.42 y 0.48.

![Curva de costo esperado vs umbral.](../figuras/F5_02_curva_costo_umbral.png)

La política tricotómica es:

| Rango | Decisión |
| :--- | :--- |
| `p < 0.3584` | Aprobación automática |
| `0.3584 ≤ p ≤ 0.5916` | Zona gris — revisión manual |
| `p > 0.5916` | Rechazo automático |

| Indicador | OOF | Validación |
| :--- | ---: | ---: |
| Aprobación automática | 55.95% | 55.17% |
| Zona gris | 25.00% | 25.36% |
| Rechazo automático | 19.05% | 19.47% |
| Automatización | 75.00% | 74.64% |
| Costo por solicitante (α=0.5) | S/ 60.18 | S/ 59.23 |
| Reducción vs. aprobar a todos | 58.59% | 59.24% |

La automatización en validación es 74.64%, aproximadamente 75%. La carga de revisión es de 2,029 casos/año (≈8 por día) y S/ 10,144/año.

![Política de zona gris.](../figuras/F5_03_politica_zona_gris.png)

---

## 5. Auditoría de equidad

| Atributo | DIR | IC 95% | Dictamen |
| :--- | ---: | :--- | :---: |
| Género | 0.8283 | [0.8151, 0.8413] | PASS |
| Educación | 0.6608 | [0.6053, 0.7153] | FAIL |
| Estado civil | 0.7559 | [0.7329, 0.7798] | FAIL |
| Edad (≤30 vs >30) | 0.6060 | [0.5887, 0.6231] | FAIL |
| Rating regional | 0.5621 | [0.5466, 0.5792] | FAIL |
| Ocupación | 0.3069 | [0.2398, 0.3575] | FAIL |
| Tipo de ingreso | 0.6978 | [0.6865, 0.7079] | FAIL |

El modelo cumple paridad de género, pero no la regla de cuatro quintos en la mayoría de atributos. Las brechas son consistentes con las diferencias de tasa base y con proxies socioeconómicos. No se declara equidad global.

![Paridad por educación.](../figuras/F5_05_paridad_educacion.png)

**Proxies principales:** `ORGANIZATION_TYPE` (gain 7.44%, Cramér's V 0.3208 con género), `OCCUPATION_GROUP`, `NAME_INCOME_TYPE` y `REGION_RATING_CLIENT`. La auditoría completa está en `reporte_auditoria_sesgos.pdf`.

---

## 6. Explicabilidad SHAP

Se calcularon valores TreeSHAP exactos sobre 5,000 solicitudes. El error de aditividad fue 0.000000.

| Ranking | Variable | Mean abs SHAP |
| ---: | :--- | ---: |
| 1 | EXT_SOURCE_MEAN | 0.2714 |
| 2 | EXT_SOURCE_PROD | 0.2086 |
| 3 | ORGANIZATION_TYPE | 0.1276 |
| 4 | CREDIT_TO_GOODS_RATIO | 0.1148 |
| 5 | ANNUITY_TO_CREDIT_RATIO | 0.1100 |

![SHAP summary global.](../figuras/F5_07_shap_summary.png)

Los Top-5 por perfil están en `salida_fase5/shap_top5_por_perfil.csv`. Los scores externos dominan; `ORGANIZATION_TYPE` aparece en el Top-3 de casi todos los perfiles, lo que confirma su riesgo de proxy.

---

## 7. Model card

La model card completa está en `model_card.md`. Resume información del modelo, uso previsto, datos, rendimiento, equidad, explicabilidad, limitaciones, aspectos legales y monitoreo. Su veredicto es: **prototipo académico, no aprobado para producción sin mitigación y revisión legal**.

---

## 8. Revisión del proceso CRISP-DM

### 8.1 Qué funcionó

- La separación train/val y el pipeline anti-leakage de Fase 3 permitieron una evaluación limpia.
- La escalera de modelos de Fase 4 justificó LightGBM frente a LogReg y XGBoost.
- La calibración Saerens-Elkan permitió conciliar el umbral raw con la PD.
- La zona gris redujo el costo esperado y mantuvo la automatización cerca del 75%.
- SHAP y la auditoría de proxies dieron evidencia accionable.

### 8.2 Qué se corrigió

- El umbral se eligió sobre OOF, no sobre `val`.
- La CV se ejecutó con los hiperparámetros finales.
- Se eliminó `NAME_TYPE_SUITE` y se agrupó `OCCUPATION_TYPE`.
- Se documentaron las limitaciones de Fase 4 y las cifras inconsistentes.
- Se actualizó Jira y se regeneró el PDF de Fase 4.

### 8.3 Lecciones aprendidas

- El rendimiento técnico no basta: la equidad es un criterio de aceptación.
- Los proxies socioeconómicos pueden reintroducir sesgos aunque las variables protegidas estén excluidas.
- La calibración es obligatoria si el score se usa como PD.
- La revisión manual debe presupuestarse y monitorearse.

---

## 9. Decisión y siguientes pasos

**Decisión:** continuar a Fase 6 (Implementación Analítica) con el modelo final como prototipo, condicionado a:
1. No usar en producción sin mitigación de sesgos y aprobación legal.
2. Monitorear DIR, calibración y tasa de zona gris.
3. Evaluar en Fase 6 la exclusión de `ORGANIZATION_TYPE` y `REGION_RATING_CLIENT`.
4. Completar la API con validaciones de entrada, OpenAPI, Docker y prueba extremo a extremo.
5. Verificar que no se registren datos personales en logs.

**Handoff a Fase 6:**
- `models/modelo_final_lgbm.pkl`
- `models/metadata_inferencia_final.json`
- `salida_fase5/final_feature_config.json`
- `salida_fase5/umbral_decision.json`
- `salida_fase5/politica_decision.json`
- `model_card.md`
- `reporte_auditoria_sesgos.pdf`
- `shap_top5_por_perfil.csv`
- `shap_proxy_audit.csv`

---

## 10. Limitaciones y conclusiones

1. El modelo cumple las metas técnicas del Charter (ROC-AUC 0.78784, KS 0.43786, costo S/79.62).
2. La política de zona gris reduce el costo a S/59.23 por solicitante con α=0.5.
3. La equidad no se cumple en educación, edad, estado civil, región, ocupación e ingreso; solo género pasa.
4. Los datos son de 2018 y no hay validación temporal.
5. El modelo es un prototipo académico; su uso real requiere mitigación, monitoreo y aprobación legal.

---

## Referencias

[1] P. Chapman et al., "CRISP-DM 1.0: Step-by-step data mining guide," SPSS Inc., 2000.  
[2] Home Credit Group, "Home Credit Default Risk," Kaggle Competition, 2018.  
[3] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in Proc. NeurIPS, 2017.  
[4] M. Mitchell et al., "Model cards for model reporting," in Proc. FAT* 2019, pp. 220–229.  
[5] Congreso de la República del Perú, "Ley N.° 29733, Ley de Protección de Datos Personales," 2011.  
[6] Superintendencia de Banca, Seguros y AFP (SBS), "Reglamento de Gestión de Riesgo de Crédito — Resolución SBS N.° 3780-2011," 2011.  
[7] S. Lessmann et al., "Benchmarking state-of-the-art classification algorithms for credit scoring: An update of research," European Journal of Operational Research, vol. 247, no. 1, pp. 124–136, 2015.  
[8] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in Proc. KDD, 2016.  
[9] G. Ke et al., "LightGBM: A highly efficient gradient boosting decision tree," in Proc. NeurIPS, 2017.
