# Reporte de Auditoría de Sesgos — Fase 5

**Proyecto:** Sistema Predictivo de Riesgo Crediticio — Grupo 12  
**Modelo:** `models/modelo_final_lgbm.pkl`  
**Política:** aprobación automática `p < 0.3584`; zona gris `[0.3584, 0.5916]`; rechazo automático `p > 0.5916`  
**Conjunto de auditoría:** `val.parquet` (61,503 solicitudes)  
**Marco:** Ley N.° 29733 y normativa SBS; regla de cuatro quintos (DIR ≥ 0.80)

---

## 1. Resultado global

| Atributo | DIR | IC 95% bootstrap | Grupos elegibles | Dictamen |
| :--- | ---: | :--- | ---: | :---: |
| Género | **0.8283** | [0.8151, 0.8413] | 2 | **PASS** |
| Educación | **0.6608** | [0.6053, 0.7153] | 4 | **FAIL** |
| Estado civil | **0.7559** | [0.7329, 0.7798] | 5 | **FAIL** |
| Edad (≤30 vs >30) | **0.6060** | [0.5887, 0.6231] | 2 | **FAIL** |
| Rating regional | **0.5621** | [0.5466, 0.5792] | 3 | **FAIL** |
| Ocupación | **0.3069** | [0.2398, 0.3575] | 18 | **FAIL** |
| Tipo de ingreso | **0.6978** | [0.6865, 0.7079] | 4 | **FAIL** |

**Veredicto:** el modelo cumple paridad de género, pero **no cumple** la regla de 0.80 en educación, edad, estado civil, región, ocupación e ingreso. No se declara equidad global. El modelo se considera un prototipo académico y no debe usarse en producción sin mitigación y revisión legal.

---

## 2. Género

| Grupo | n | Tasa base mora | Aprobación automática | Rechazo automático | Zona gris | TPR buenos | FPR malos | Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F | 40,561 | 6.99% | 58.59% | 16.84% | 24.56% | 61.46% | 20.49% | 0.1579 |
| M | 20,940 | 10.17% | 48.53% | 24.57% | 26.91% | 52.51% | 13.39% | 0.1897 |

La diferencia refleja la distinta tasa base de mora entre grupos. La política de zona gris mejora la paridad respecto al umbral único, pero la brecha persiste. DIR = 0.8283, apenas por encima de 0.80.

![Paridad por género.](../figuras/F5_04_paridad_genero.png)

---

## 3. Educación

| Grupo | n | Tasa base | Aprobación | Zona gris |
| :--- | ---: | ---: | ---: | ---: |
| Higher education | 15,061 | 5.20% | 66.57% | 21.29% |
| Incomplete higher | 1,988 | 7.90% | 48.89% | 28.82% |
| Lower secondary | 791 | 10.37% | 43.99% | 30.34% |
| Secondary / secondary special | 43,623 | 9.04% | 51.71% | 26.52% |

DIR = 0.6608. El gradiente es monotónico: a menor nivel educativo, menor aprobación automática. La variable educación está excluida del modelo, pero los proxies socioeconómicos (`ORGANIZATION_TYPE`, `NAME_INCOME_TYPE`, ocupación) trasladan parte de la brecha.

![Paridad por educación.](../figuras/F5_05_paridad_educacion.png)

---

## 4. Edad, región y otros proxies

| Atributo | Grupo menor tasa | Grupo mayor tasa | DIR |
| :--- | :--- | :--- | ---: |
| Edad | ≤30: 35.45% | >30: 58.50% | 0.6060 |
| Rating regional | 3: 41.22% | 1: 73.33% | 0.5621 |
| Ocupación | Low-skill laborers: 21.41% | Accountants: 69.76% | 0.3069 |
| Tipo de ingreso | Working: 47.85% | Pensioner: 68.57% | 0.6978 |

![Paridad por edad y región.](../figuras/F5_06_paridad_edad_region.png)

La regulación de Fase 1 decía que `REGION_RATING_CLIENT` solo se permitía si la paridad era ≥ 0.80. Con DIR 0.5621, el modelo final **no cumple** esa regla. Se mantiene como proxy de riesgo macroeconómico, pero debe documentarse como excepción y monitorearse.

---

## 5. Auditoría de proxies

| Variable | En modelo | Gain % | Asociación máxima con atributo protegido | Atributo | Riesgo |
| :--- | :---: | ---: | ---: | :--- | :--- |
| OCCUPATION_TYPE (raw) | No | 0.00 | 0.5763 | Género | Alto |
| ORGANIZATION_TYPE | Sí | 7.44 | 0.3208 | Género | Alto |
| NAME_INCOME_TYPE | Sí | 0.09 | 0.1675 | Género | Medio |
| EXT_SOURCE_1 | Sí | 1.53 | 0.0933 | Género | Bajo |
| EDAD_ANIOS | Sí | 0.69 | 0.0932 | Estado civil | Bajo |
| DAYS_BIRTH | Sí | 0.93 | 0.0932 | Estado civil | Bajo |
| REGION_RATING_CLIENT | Sí | 0.10 | 0.0695 | Educación | Bajo |

`OCCUPATION_TYPE` fue reemplazada por `OCCUPATION_GROUP`; aun así, la ocupación raw sigue mostrando una asociación alta con género, lo que confirma el riesgo de proxy. `ORGANIZATION_TYPE` es la tercera variable por gain (7.44%) y tiene asociación alta con género; es el principal proxy dentro del modelo final.

---

## 6. Calibración por grupo

El Brier Score es peor en hombres (0.1897), jóvenes (0.2363), rating regional 3 (0.2189) y ocupaciones de baja calificación (0.3085). Esto indica que el modelo está menos calibrado en los grupos de mayor riesgo. Si el score se usa para provisiones o precios, se requiere calibración por grupo o un modelo de PD separado.

---

## 7. Mitigaciones aplicadas y pendientes

**Aplicadas en Fase 5:**
- Eliminación de `NAME_TYPE_SUITE`.
- Agrupación de `OCCUPATION_TYPE` en seis macro-categorías.
- Auditoría de proxies y calibración por grupo.
- Documentación de límites y riesgos residuales.

**Pendientes para Fase 6 / producción:**
- Evaluar la exclusión o transformación de `ORGANIZATION_TYPE`, `NAME_INCOME_TYPE` y `REGION_RATING_CLIENT`.
- Revisar si la edad debe anonimizarse por rangos y si su uso está justificado actuarialmente.
- Diseñar una política de revisión humana que priorice grupos con menor aprobación automática, sin usar umbrales específicos por grupo sin aprobación legal.
- Monitorear DIR y tasas de aprobación por grupo de forma trimestral.
- Validar con datos temporales fuera de la muestra 2018.

---

## 8. Conclusión

El modelo final es técnicamente sólido, pero **no es equitativo según la regla de cuatro quintos** en la mayoría de atributos. La única paridad que cumple es género (0.8283). La model card debe declarar este resultado y condicionar cualquier uso real a mitigación, monitoreo y aprobación de Riesgos/Cumplimiento.
