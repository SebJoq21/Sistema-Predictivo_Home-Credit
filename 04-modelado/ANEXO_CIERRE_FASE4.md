# Anexo de Cierre y Limitaciones de la Fase 4 — Modelado (CRISP-DM)

**Proyecto:** Sistema Predictivo de Riesgo Crediticio (Home Credit Default Risk) — Grupo 12  
**Fase CRISP-DM:** Fase 4 — Modelado  
**Estado del modelo:** Candidato v1 (`models/modelo_candidato_lgbm.pkl`), pendiente de optimización y congelamiento en Fase 5  
**Fecha de cierre documental:** 30/11/2026

---

## 1. Propósito

Este anexo documenta las verificaciones, limitaciones metodológicas, excepciones de gobernanza y correcciones de consistencia identificadas al cierre de la Fase 4. Su objetivo es dejar trazabilidad completa antes de iniciar la Fase 5 (Evaluación), sin reentrenar el modelo candidato ni alterar sus artefactos históricos.

El modelo de Fase 4 se conserva como **candidato v1**. La Fase 5 (`SCRUM-41`) entrenará y congelará el modelo final, incorporando las decisiones de gobernanza y equidad que aquí se dejan planteadas.

---

## 2. Verificación de reproducibilidad

Se cargó `models/modelo_candidato_lgbm.pkl` y se recalcularon las métricas sobre `data/processed/val.parquet`:

| Verificación | Resultado |
| :--- | :--- |
| Tipo de modelo | `LGBMClassifier` |
| Variables de entrada | 240 (`n_features_in_ = 240`) |
| Iteraciones efectivas | `best_iteration_ = 929` |
| ROC-AUC val recalculado | **0.78865** |
| PR-AUC val recalculado | **0.28720** |
| KS val recalculado | **0.44086** |
| Costo óptimo por solicitante | **S/ 79.3303** |
| Umbral óptimo preliminar | **0.445** |
| Diferencia máxima con `preds_gbdt_val.npz` | **2.98e-08** |

**Dictamen:** las métricas reportadas en `metrics_gbdt.json` y las predicciones guardadas son reproducibles y consistentes con el modelo serializado.

---

## 3. Limitaciones metodológicas

### 3.1 Early stopping sobre `val.parquet`

`04-modelado/scripts/train_gbdt.py` y `04-modelado/scripts/run_xgb_worker.py` usan `val.parquet` como `eval_set` para la parada temprana. Por tanto, el número de árboles se seleccionó observando el conjunto que luego se reporta como *hold-out*. La partición sigue siendo disjunta a nivel de cliente, pero la evaluación es ligeramente optimista.

**Cuantificación:** se reentrenó LightGBM con los hiperparámetros finales y un número fijo de 679 árboles (media de `best_iter` de la validación cruzada), sin early stopping sobre `val`:

| Modelo | ROC-AUC val | Diferencia |
| :--- | ---: | ---: |
| Original con early stopping (929 árboles) | 0.78865 | — |
| Limpio con 679 árboles fijos | 0.78777 | −0.00088 |

**Conclusión:** el efecto es pequeño y no cambia el cumplimiento del Charter (ROC-AUC ≥ 0.75). Debe declararse en el informe y corregirse en el modelo final de Fase 5.

### 3.2 La validación cruzada no corresponde exactamente al modelo final

La validación cruzada de `cross_validation.py` usa una configuración exploratoria distinta a la del modelo final:

| Modelo | Configuración CV | Configuración final |
| :--- | :--- | :--- |
| LightGBM | `n_estimators=450`, `learning_rate=0.05` | `n_estimators=1500`, `learning_rate=0.03`, 929 árboles |
| XGBoost | `n_estimators=260`, sin early stopping | `n_estimators=450`, early stopping, 448 árboles |

Por ello, la tabla `comparativa_modelos.csv` juxtapone una CV exploratoria con un hold-out del modelo final. Se recalculó la CV de LightGBM con los hiperparámetros exactos del modelo final:

| Métrica CV 5-Fold | Reportada en Fase 4 | Recalculada con params finales |
| :--- | ---: | ---: |
| ROC-AUC media | 0.78092 | **0.78246** |
| ROC-AUC desv. estándar | 0.00268 | **0.00245** |
| PR-AUC media | 0.27206 | **0.27337** |
| KS media | 0.42383 | **0.42706** |
| `best_iter` media | — | **679.2** |

**Conclusión:** la diferencia es pequeña, pero la CV reportada debe etiquetarse como exploratoria. El modelo final de Fase 5 se evaluará con sus propios hiperparámetros y predicciones OOF.

### 3.3 Umbral preliminar optimizado sobre `val.parquet`

El umbral 0.445 se eligió minimizando el costo esperado sobre `val.parquet`. Es un valor **preliminar**, no definitivo. La Fase 5 debe elegir el umbral con predicciones *out-of-fold* (OOF) sobre `train` y reservar `val` para la confirmación final.

Además, los scores del modelo están afectados por `scale_pos_weight ≈ 11.39`, por lo que no son probabilidades calibradas. Un score raw de 0.445 equivale aproximadamente a una PD calibrada de 0.066–0.077. El umbral económico teórico es:

$$ \tau_{PD}^* = \frac{C_{FP}}{C_{FN}+C_{FP}} = \frac{150}{1800+150} = 0.0769 $$

La Fase 5 reportará ambos umbrales: raw y PD calibrada.

---

## 4. Excepciones y brechas de gobernanza

La Fase 1 definió reglas para variables sensibles y proxies. El modelo candidato las incumple parcialmente:

| Variable | Regla de Fase 1 | Situación en Fase 4 | Decisión |
| :--- | :--- | :--- | :--- |
| `NAME_TYPE_SUITE` | “Excluir por defecto salvo justificación” | Incluida como categórica | Excepción temporal; se eliminará en el modelo final de Fase 5 |
| `OCCUPATION_TYPE` | “Permitida solo agregada; vigilar leakage ocupacional” | Incluida en crudo (31.35% nulos) | Evaluar versión agregada o exclusión en Fase 5 |
| `REGION_RATING_CLIENT` | “Permitida solo si paridad ≥ 0.8” | Incluida; paridad exploratoria ≈ 0.55 | Prioridad alta en auditoría de Fase 5 |
| `REGION_RATING_CLIENT_W_CITY` | “Igual que anterior” | Incluida | Auditar junto con la anterior |
| `DAYS_BIRTH` / `EDAD_ANIOS` | “Evaluar excluir/anonimizar por rangos” | Ambas incluidas; son duplicados lineales | Conservar una sola en el modelo final |
| `EXT_SOURCE_*` | “Auditoría de sesgo heredado en Fase 5” | Pendiente | Auditoría SHAP/paridad en Fase 5 |

### 4.1 Evidencia de ablación

Se evaluaron cinco escenarios con LightGBM, 679 árboles fijos y sin early stopping sobre `val`. La DIR se calculó sobre la aprobación automática en el umbral de costo de cada escenario; es una comparación exploratoria, no la política final.

| Escenario | Features | ROC-AUC | PR-AUC | KS | Costo S/ | MCC | DIR género | DIR educación | DIR edad |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base 240 | 240 | 0.78777 | 0.28640 | 0.43936 | 79.3669 | 0.25449 | 0.8563 | 0.7422 | 0.6944 |
| Sin `NAME_TYPE_SUITE` | 239 | 0.78619 | 0.28611 | 0.43365 | 80.2912 | 0.25601 | 0.8615 | 0.7477 | 0.7030 |
| Sin `OCCUPATION_TYPE` | 239 | 0.78571 | 0.28355 | 0.43186 | 80.6180 | 0.25450 | 0.8817 | 0.7792 | 0.7015 |
| Sin ambas | 238 | 0.78601 | 0.28458 | 0.43475 | 79.9815 | 0.25025 | 0.8781 | 0.7577 | 0.6881 |
| Sin ambas + región | 236 | 0.78590 | 0.28437 | 0.43585 | 79.9985 | 0.25672 | 0.8838 | 0.7623 | 0.7044 |

**Lectura:**

1. Quitar `NAME_TYPE_SUITE` cuesta aproximadamente −0.0016 AUC y +S/0.92 de costo; es una exclusión barata y justificada por gobernanza.
2. Quitar `OCCUPATION_TYPE` mejora la DIR de educación de 0.742 a 0.779, pero no alcanza 0.80.
3. Quitar ambas variables no resuelve la equidad: educación queda en 0.758 y edad en 0.688.
4. Incluso excluyendo también las dos variables de región, educación queda en 0.762 y edad en 0.704. La brecha es sistémica y requiere la auditoría completa de Fase 5 (ingreso, organización, edad, `EXT_SOURCE`, etc.).

**Conclusión:** la exclusión de `NAME_TYPE_SUITE` y `OCCUPATION_TYPE` es una decisión de gobernanza necesaria, pero no sustituye la mitigación de sesgos de Fase 5.

---

## 5. Correcciones de consistencia documental

| Hallazgo | Evidencia | Corrección aplicada |
| :--- | :--- | :--- |
| Cifras de zona gris inconsistentes | Informe: 26.44% gris / 73.56% automático. `prueba_servicio_inferencia.json`: 26.68% / 73.32% | Se corrige el informe a 26.68% / 73.32%; se aclara que no se alcanza el 75% y que la política definitiva se fija en Fase 5 |
| Latencia | Informe: “< 15 ms”. Artefactos de prueba: 80–327 ms en `TestClient` según la ejecución | Se corrige la afirmación; se indica que es una medición preliminar con overhead de `TestClient` y que el benchmark con warm-up corresponde a Fase 6 |
| Guion de exposición | `README.md` enlaza `GUION_EXPOSICION_FASE4_MODELADO.md`, eliminado en el commit `e388a27` | Se elimina el enlace del README |
| Comandos de reproducción incompletos | README omite `evaluate_statistical_tests.py` y `build_deliverables.py` | Se añaden ambos comandos |
| Inventario de tablas | `DOCUMENTACION_FASE4_MODELADO.md` indica 9 tablas CSV; hay 10 únicas en `salida_fase4/tablas/` | Se corrige el inventario |
| Notebook | `fase4_modelado.ipynb` lee artefactos; no reentrena | Se aclara que es demostrativo y que el entrenamiento se reproduce con los scripts |

---

## 6. Reproducibilidad y gestión

| Observación | Impacto | Acción |
| :--- | :--- | :--- |
| `train_gbdt.py` reutiliza `modelo_candidato_lgbm.pkl` si existe y hardcodea `t_lgbm = 74.1` | Un cambio de datos/código no reentrena silenciosamente | Documentado; Fase 5 usará scripts nuevos y forzará reentrenamiento |
| Artefactos XGBoost (`*_xgb_only*`) ignorados por `.gitignore` | Un clon nuevo no los tiene | Se regeneran con `run_xgb_worker.py`; el resumen está en `metrics_gbdt.json` |
| `evaluate_statistical_tests.py` hardcodea `w=11.3871` y conclusiones | Si cambia el desbalance, el texto puede quedar obsoleto | Documentado; Fase 5 calculará el peso desde `train` |
| Jira SCRUM-8 y SCRUM-30 a SCRUM-35 en “Por hacer” | La Fase 4 no aparece cerrada en Jira | Se actualizan a “Finalizado” con comentarios y enlaces a artefactos |
| `README.md` raíz vacío | Mala presentación del repositorio | Se completará en el cierre del proyecto |

---

## 7. Dictamen de cierre

1. **La Fase 4 es técnicamente válida y reproducible.** El modelo candidato cumple el Charter: ROC-AUC 0.78865 ≥ 0.75, KS 0.44086 ≥ 0.40 y costo S/79.33 (reducción 45.41% frente a aprobar a todos).
2. **La Fase 4 no está exenta de limitaciones.** El early stopping sobre `val`, la diferencia entre CV y modelo final, y el umbral preliminar deben declararse; su impacto medido es pequeño.
3. **El modelo se acepta como candidato v1.** No se reentrena en Fase 4. La Fase 5 (`SCRUM-36` a `SCRUM-42`) entrenará el modelo final, elegirá el umbral OOF, definirá la zona gris, auditará sesgos, calculará SHAP y emitirá la model card.
4. **Las excepciones de gobernanza quedan documentadas.** `NAME_TYPE_SUITE` se eliminará en el modelo final; `OCCUPATION_TYPE` se evaluará agregada o excluida; `REGION_RATING_CLIENT` y `EXT_SOURCE_*` serán auditadas.
5. **Se autoriza el paso a Fase 5** con las limitaciones y decisiones aquí registradas.

---

## 8. Artefactos de evidencia

- `salida_fase4/tablas/ablacion_gobernanza_fase4.csv`
- `salida_fase4/tablas/cv_params_finales.csv`
- `salida_fase4/metrics_gbdt.json`
- `salida_fase4/preds_gbdt_val.npz`
- `models/modelo_candidato_lgbm.pkl`
- `models/metadata_inferencia.json`
- `prueba_servicio_inferencia.json`
