# Fase 6: Despliegue / Implementación Analítica (CRISP-DM)

Esta carpeta contiene los entregables finales de la Fase 6 del proyecto **Sistema Predictivo de Riesgo Crediticio — Home Credit (Grupo 12)**.

## Estructura

- `docs/06_informe_despliegue.md`: Informe completo de la Fase 6 (Plan de Despliegue, Monitoreo, Informe Final del Proyecto y Revisión).
- `docs/plan_monitoreo_mantenimiento.md`: Matriz de KPIs (PSI, Brier Score, ROC-AUC, Zona Gris, DIR, latencia y privacidad), política de reentrenamiento y hoja de ruta previa a producción.
- `docs/guia_despliegue_render_vercel.md`: Guía paso a paso para desplegar el backend Docker (`FastAPI`) en **Render** (`render.yaml`) y la interfaz interactiva (`frontend/`) en **Vercel**.
- `scripts/test_e2e_inference.py`: Suite automatizada de pruebas extremo a extremo (E2E) y benchmark de latencia con *warm-up*.
- `salida_fase6/e2e_and_benchmark_results.json`: Evidencia ejecutada de las 7 pruebas E2E (`PASS`) y métricas de latencia.

## Ejecución rápida

### 1. Backend con Docker Compose (local)
```bash
docker compose up --build
```
La documentación interactiva OpenAPI queda disponible en `http://localhost:8000/docs`.

### 2. Frontend interactivo (local)
```bash
cd frontend
npm install
npm run dev
```
La interfaz se abre en `http://localhost:5173` apuntando por defecto a `http://localhost:8000` (configurable con `VITE_API_URL`).

### 3. Ejecutar la suite E2E y benchmark de latencia
```bash
python 06-despliegue/scripts/test_e2e_inference.py
```

### 4. Despliegue en la nube (Render + Vercel)
Consulta [`docs/guia_despliegue_render_vercel.md`](docs/guia_despliegue_render_vercel.md) para desplegar el contenedor de inferencia en **Render** (usando `render.yaml`) y el frontend en **Vercel**.

> **Nota de gobernanza:** Este despliegue corresponde a un **prototipo académico**. No está aprobado para uso en producción real sin mitigación de sesgos (`DIR < 0.80` en educación, edad, región y ocupación) y aprobación legal.
