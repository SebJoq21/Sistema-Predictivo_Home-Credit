# Guía de Despliegue en la Nube — Render (Backend) + Vercel (Frontend)

Esta guía detalla cómo desplegar el **Sistema Predictivo de Riesgo Crediticio — Home Credit** con una arquitectura desacoplada de dos capas:

1. **Backend de Inferencia (`FastAPI` + `LightGBM` + `Docker`)** en **Render**.
2. **Interfaz Web Interactiva (`React` + `Vite` + `Tailwind CSS`)** en **Vercel**.

---

## Arquitectura Desplegada

```mermaid
flowchart LR
    U["Usuario / Evaluador"] --> V["Vercel (Frontend)<br/>frontend/ (React + Vite)"]
    V -->|"HTTPS POST /predict<br/>GET /health · /model/info"| R["Render (Backend Docker)<br/>services/inference-service/"]
    R --> M["modelo_final_lgbm.pkl (2.53 MB)<br/>metadata_inferencia_final.json"]
```

---

## Parte 1: Desplegar el Backend en Render (`FastAPI` + `Docker`)

El repositorio ya incluye [`render.yaml`](../../render.yaml) en la raíz y [`services/inference-service/Dockerfile`](../../services/inference-service/Dockerfile) preparado con:
- Copia interna de los artefactos finales (`modelo_final_lgbm.pkl` y `metadata_inferencia_final.json`).
- Soporte dinámico de `$PORT` (`uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}`).
- Middleware CORS configurable mediante la variable `ALLOWED_ORIGINS`.

### Opción A — Despliegue automático con Blueprint (`render.yaml`)
1. Ingresa a [Render Dashboard](https://dashboard.render.com/) y haz clic en **New + → Blueprint**.
2. Conecta el repositorio `Sistema-Predictivo_Home-Credit`.
3. Render detectará automáticamente `render.yaml` y creará el servicio web `home-credit-inference-api` (plan `free`, runtime `Docker`).
4. Haz clic en **Apply** y espera a que finalice el build (2–4 minutos).
5. Verifica que responda correctamente abriendo:
   - `https://<tu-servicio>.onrender.com/health`
   - `https://<tu-servicio>.onrender.com/docs`

### Opción B — Creación manual como Web Service
Si prefieres crearlo manualmente en **New + → Web Service**:
- **Language / Runtime:** `Docker`
- **Dockerfile Path:** `services/inference-service/Dockerfile`
- **Docker Build Context Directory:** `.` *(raíz del repositorio)*
- **Health Check Path:** `/health`
- **Variables de entorno:**
  - `ALLOWED_ORIGINS=*` *(luego puedes restringirlo a tu URL exacta de Vercel, p. ej. `https://home-credit-risk.vercel.app`)*
  - `MODELS_DIR=/app/models`
  - `MODEL_FILENAME=modelo_final_lgbm.pkl`
  - `METADATA_FILENAME=metadata_inferencia_final.json`

---

## Parte 2: Desplegar el Frontend en Vercel (`React` + `Vite`)

1. Ingresa a [Vercel Dashboard](https://vercel.com/new) e importa el repositorio `Sistema-Predictivo_Home-Credit`.
2. En la configuración del proyecto:
   - **Root Directory:** `frontend`
   - **Framework Preset:** `Vite` *(detectado automáticamente)*
   - **Build Command:** `npm run build`
   - **Output Directory:** `dist`
3. Agrega la variable de entorno en **Environment Variables**:
   - **Key:** `VITE_API_URL`
   - **Value:** `https://<tu-servicio>.onrender.com` *(sin barra `/` al final)*
4. Haz clic en **Deploy**.
5. *(Opcional recomendado)* Una vez obtengas la URL final de Vercel (ej. `https://tu-proyecto.vercel.app`), actualiza `ALLOWED_ORIGINS` en Render con ese dominio exacto para restringir CORS en producción.

---

## Notas Operativas del Plan Gratuito

- **Cold Start en Render:** las instancias gratuitas de Render entran en reposo tras 15 minutos sin tráfico; la primera petición puede tardar entre 30 y 50 segundos mientras arranca el contenedor y carga `modelo_final_lgbm.pkl`. Las peticiones posteriores responden en ~80 ms.
- **Protección PII (Ley N.° 29733):** la interfaz incluye un botón **Prueba PII (Ley 29733)** que envía `dni` y `nombre` a `/predict` para demostrar en vivo el rechazo `HTTP 422 Unprocessable Entity` sin registrar datos personales en logs.
- **Gobernanza:** la interfaz muestra de forma permanente el aviso de prototipo académico conforme a la *Model Card* (`05-evaluacion/docs/model_card.md`).
