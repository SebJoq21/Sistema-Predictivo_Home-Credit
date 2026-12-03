# Reglas de la Zona Gris de Revisión Humana — Fase 5

**Proyecto:** Sistema Predictivo de Riesgo Crediticio — Grupo 12  
**Modelo:** `models/modelo_final_lgbm.pkl`  
**Artefacto:** `salida_fase5/politica_decision.json`

---

## 1. Regla tricotómica

| Rango del score raw | Decisión | Acción operativa |
| :--- | :--- | :--- |
| `p < 0.3584` | **APROBAR_AUTOMATICO** | Aprobación sin intervención humana |
| `0.3584 ≤ p ≤ 0.5916` | **ZONA_GRIS_REVISION_MANUAL** | Derivar a analista de riesgo |
| `p > 0.5916` | **RECHAZAR_AUTOMATICO** | Rechazo sin intervención humana |

El score `p` es la probabilidad raw del modelo final. No debe interpretarse como PD calibrada; para reportes regulatorios usar la PD calibrada (umbral 0.0675).

---

## 2. Resultados de la política

| Indicador | OOF train | Validación hold-out |
| :--- | ---: | ---: |
| Aprobación automática | 55.95% | 55.17% |
| Zona gris | 25.00% | 25.36% |
| Rechazo automático | 19.05% | 19.47% |
| Automatización total | 75.00% | 74.64% |
| Costo por solicitante (α=0.5) | S/ 60.18 | S/ 59.23 |
| Reducción vs. aprobar a todos | 58.59% | 59.24% |

La automatización en validación es 74.64%, ligeramente por debajo del 75% meta del *Business Case* (diferencia 0.36 pp). Se acepta como **≈75%** y se ajustará en Fase 6 si el negocio exige el valor exacto.

---

## 3. Escenarios de revisión manual

La revisión manual se modela con un parámetro `α` que representa la fracción del error esperado que el analista logra corregir:

| Escenario | Costo OOF por solicitante | Costo val por solicitante |
| :--- | ---: | ---: |
| α = 0.0 (la revisión no mejora) | S/ 70.17 | S/ 69.48 |
| α = 0.5 (caso base) | S/ 60.18 | S/ 59.23 |
| α = 1.0 (revisión perfecta) | S/ 50.19 | S/ 49.25 |

El caso base α=0.5 es conservador: asume que la revisión corrige la mitad del error esperado de los casos grises. El costo de revisión es S/ 5 por caso.

---

## 4. Capacidad operativa

| Indicador | Valor |
| :--- | ---: |
| Solicitudes anuales asumidas | 8,000 |
| Casos en zona gris | 25.36% |
| Revisiones manuales/año | 2,029 |
| Revisiones/día (250 días) | ≈8.1 |
| Horas/año (0.5 h por caso) | ≈1,014 |
| Costo anual de revisión | S/ 10,144 |

La carga es operativamente manejable: aproximadamente 8 revisiones por día.

---

## 5. Reglas operativas

1. **Prioridad de revisión:** ordenar la cola por cercanía al umbral 0.445 y por monto de crédito solicitado.
2. **Información para el analista:** score, PD calibrada, Top-5 factores SHAP y variables de comportamiento de pago. No mostrar variables protegidas.
3. **Decisión del analista:** aprobar, rechazar o solicitar información adicional. Registrar motivo.
4. **Trazabilidad:** guardar `SK_ID_CURR`, score, decisión, motivo y timestamp. No registrar nombres, DNI, dirección ni teléfono.
5. **Recalibración:** revisar la política si la tasa de zona gris se desvía más de 3 pp del 25% o si el costo por solicitante cambia más de 10%.
6. **Gobierno:** la política debe ser aprobada por Riesgos y Cumplimiento antes de cualquier uso real.

---

## 6. Justificación de los límites

Los límites L=0.3584 y U=0.5916 se eligieron sobre OOF con una banda de 25% de zona gris alrededor del umbral económico y minimizando el costo esperado con α=0.5. La confirmación en `val` produce 25.36% de zona gris. Los límites son preliminares y deben monitorearse.

![Distribución de scores y política tricotómica.](../figuras/F5_03_politica_zona_gris.png)
