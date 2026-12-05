# Fase 6: Despliegue / Implementación Analítica (CRISP-DM)

Esta carpeta contiene los entregables finales de la Fase 6 del proyecto **Sistema Predictivo de Riesgo Crediticio — Home Credit (Grupo 12)**.

## Estructura

- `docs/06_informe_despliegue.md`: Informe completo de la Fase 6 (Plan de Despliegue, Monitoreo, Informe Final del Proyecto y Revisión).
- `docs/plan_monitoreo_mantenimiento.md`: Matriz de KPIs (PSI, Brier Score, ROC-AUC, Zona Gris, DIR, latencia y privacidad), política de reentrenamiento y hoja de ruta previa a producción.
- `scripts/test_e2e_inference.py`: Suite automatizada de pruebas extremo a extremo (E2E) y benchmark de latencia con *warm-up*.
- `salida_fase6/e2e_and_benchmark_results.json`: Evidencia ejecutada de las 7 pruebas E2E (`PASS`) y métricas de latencia.

## Ejecución rápida

### 1. Ejecutar con Docker Compose
```bash
docker compose up --build
```
La documentación interactiva OpenAPI queda disponible en `http://localhost:8000/docs`.

### 2. Ejecutar la suite E2E y benchmark de latencia
```bash
python 06-despliegue/scripts/test_e2e_inference.py
```

> **Nota de gobernanza:** Este despliegue corresponde a un **prototipo académico**. No está aprobado para uso en producción real sin mitigación de sesgos (`DIR < 0.80` en educación, edad, región y ocupación) y aprobación legal.
