# Reporte de Explicabilidad SHAP — Fase 5

**Proyecto:** Sistema Predictivo de Riesgo Crediticio — Grupo 12  
**Modelo:** `models/modelo_final_lgbm.pkl` (LightGBM, 239 features)  
**Muestra:** 5,000 solicitudes de `val.parquet` estratificadas por `TARGET`  
**Método:** TreeSHAP exacto (`shap.TreeExplainer`), valores en log-odds

---

## 1. Verificación de aditividad

| Indicador | Valor |
| :--- | ---: |
| Muestra | 5,000 |
| Features | 239 |
| Base value | −0.705901 |
| Error máximo de aditividad | **0.000000** |

La suma de los valores SHAP más el `base_value` reproduce exactamente el score raw del modelo. La explicación es consistente.

---

## 2. Importancia global

| Ranking | Variable | Mean abs SHAP |
| ---: | :--- | ---: |
| 1 | EXT_SOURCE_MEAN | 0.271447 |
| 2 | EXT_SOURCE_PROD | 0.208571 |
| 3 | ORGANIZATION_TYPE | 0.127596 |
| 4 | CREDIT_TO_GOODS_RATIO | 0.114838 |
| 5 | ANNUITY_TO_CREDIT_RATIO | 0.110009 |
| 6 | AMT_ANNUITY | 0.104701 |
| 7 | PREV_CNT_PAYMENT_MEAN | 0.103320 |
| 8 | BUREAU_DEBT_RATIO_MEAN | 0.094497 |
| 9 | INST_AMT_PAYMENT_SUM | 0.088883 |
| 10 | OCCUPATION_GROUP | 0.083823 |
| 11 | OWN_CAR_AGE | 0.083384 |
| 12 | EXT_SOURCE_1 | 0.078853 |
| 13 | INST_LATE_RATIO | 0.072817 |
| 14 | PREV_APP_CREDIT_RATIO_MEAN | 0.072501 |
| 15 | PREV_AMT_ANNUITY_MEAN | 0.071000 |

Los scores externos (`EXT_SOURCE_MEAN`, `EXT_SOURCE_PROD`) dominan la explicación, seguidos por ratios financieros y comportamiento de pago. Esto es coherente con la lógica de riesgo crediticio: el historial externo y la capacidad de pago son los factores más determinantes.

![SHAP summary global.](../figuras/F5_07_shap_summary.png)

![Importancia media absoluta SHAP.](../figuras/F5_08_shap_bar_top15.png)

---

## 3. Top-5 por perfil operativo

| Perfil | n | Top 1 | Top 2 | Top 3 | Top 4 | Top 5 |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| Aprobación automática | 2,727 | EXT_SOURCE_MEAN | EXT_SOURCE_PROD | ORGANIZATION_TYPE | CREDIT_TO_GOODS_RATIO | AMT_ANNUITY |
| Zona gris | 1,312 | EXT_SOURCE_MEAN | EXT_SOURCE_PROD | ORGANIZATION_TYPE | CREDIT_TO_GOODS_RATIO | PREV_CNT_PAYMENT_MEAN |
| Rechazo automático | 961 | EXT_SOURCE_MEAN | EXT_SOURCE_PROD | ANNUITY_TO_CREDIT_RATIO | ORGANIZATION_TYPE | CREDIT_TO_GOODS_RATIO |
| Jóvenes (≤30) | 737 | EXT_SOURCE_MEAN | EXT_SOURCE_PROD | ORGANIZATION_TYPE | ANNUITY_TO_CREDIT_RATIO | CREDIT_TO_GOODS_RATIO |
| Thin-file (sin buró) | 758 | EXT_SOURCE_MEAN | EXT_SOURCE_PROD | ANNUITY_TO_CREDIT_RATIO | ORGANIZATION_TYPE | CREDIT_TO_GOODS_RATIO |
| Pensionistas | 923 | EXT_SOURCE_MEAN | EXT_SOURCE_PROD | PREV_CNT_PAYMENT_MEAN | CREDIT_TO_GOODS_RATIO | AMT_ANNUITY |

`ORGANIZATION_TYPE` aparece en el Top-3 de casi todos los perfiles. Es un proxy socioeconómico con asociación alta con género (Cramér's V = 0.3208) y gain de 7.44%. Debe monitorearse y evaluarse su exclusión en una iteración futura.

---

## 4. Explicaciones locales

### Caso aprobado

![SHAP local caso aprobado.](../figuras/F5_10_shap_waterfall_aprobado.png)

### Caso en zona gris

![SHAP local caso zona gris.](../figuras/F5_10_shap_waterfall_zona_gris.png)

### Caso rechazado

![SHAP local caso rechazado.](../figuras/F5_10_shap_waterfall_rechazado.png)

En los tres casos, los scores externos y los ratios financieros explican la mayor parte de la decisión. El caso rechazado muestra una contribución negativa fuerte de `EXT_SOURCE_MEAN` y `EXT_SOURCE_PROD`, consistente con un perfil de mayor riesgo.

---

## 5. Dependencia de las principales variables

- `EXT_SOURCE_MEAN`: relación monótona negativa; a mayor score externo, menor riesgo.
- `EXT_SOURCE_PROD`: refuerza la señal combinada de los tres scores externos.
- `ORGANIZATION_TYPE`: efecto no lineal por tipo de empleador; requiere revisión de proxy.
- `CREDIT_TO_GOODS_RATIO`: a mayor ratio crédito/bien, mayor riesgo.
- `ANNUITY_TO_CREDIT_RATIO`: a mayor carga de cuota, mayor riesgo.

Las figuras de dependencia se encuentran en `figuras/F5_09_shap_dependence_*.png`.

---

## 6. Auditoría SHAP de proxies

| Variable | Mean abs SHAP global | Género F | Género M | Educación superior | Educación básica | Diferencia máxima |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ORGANIZATION_TYPE | 0.1276 | — | — | — | — | — | Ver `shap_proxy_audit.csv` |
| OCCUPATION_GROUP | 0.0838 | — | — | — | — | — | Ver `shap_proxy_audit.csv` |
| EXT_SOURCE_MEAN | 0.2714 | — | — | — | — | — | Ver `shap_proxy_audit.csv` |

El detalle completo está en `salida_fase5/shap_proxy_audit.csv`. Las variables con mayor diferencia de contribución entre grupos son candidatas a revisión de gobernanza.

---

## 7. Limitaciones

1. SHAP explica el modelo, no la causalidad.
2. Los valores están en log-odds; no son probabilidades.
3. La muestra de 5,000 casos es representativa, pero los grupos pequeños tienen intervalos amplios.
4. La explicación local debe acompañarse de revisión humana y no sustituye la decisión del analista.
5. `ORGANIZATION_TYPE` y `OCCUPATION_GROUP` son proxies; su contribución debe auditarse periódicamente.
