import { useEffect, useMemo, useState } from 'react'
import {
  Activity,
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Clock,
  ExternalLink,
  Info,
  Loader2,
  Play,
  Scale,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  XCircle,
} from 'lucide-react'
import {
  buildFeaturePayload,
  OCCUPATION_OPTIONS,
  ORGANIZATION_OPTIONS,
  PROFILE_PRESETS,
} from './presets'
import type {
  FormState,
  HealthResponse,
  ModelInfoResponse,
  PredictionResponse,
} from './types'

const API_URL = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/$/, '')
const REPO_URL = 'https://github.com/SebJoq21/Sistema-Predictivo_Home-Credit'

interface PiiErrorState {
  status: number
  detail: string
}

export default function App() {
  const [form, setForm] = useState<FormState>(PROFILE_PRESETS[0].state)
  const [activePreset, setActivePreset] = useState<string>(PROFILE_PRESETS[0].id)

  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null)
  const [apiError, setApiError] = useState<string | null>(null)

  const [loading, setLoading] = useState(false)
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null)
  const [piiError, setPiiError] = useState<PiiErrorState | null>(null)

  // Cargar /health y /model/info al iniciar
  useEffect(() => {
    let cancelled = false
    async function loadMeta() {
      try {
        const [hRes, mRes] = await Promise.all([
          fetch(`${API_URL}/health`),
          fetch(`${API_URL}/model/info`),
        ])
        if (!hRes.ok) throw new Error(`HTTP ${hRes.status}`)
        const hData: HealthResponse = await hRes.json()
        const mData: ModelInfoResponse | null = mRes.ok ? await mRes.json() : null
        if (!cancelled) {
          setHealth(hData)
          setModelInfo(mData)
          setApiError(null)
        }
      } catch {
        if (!cancelled) {
          setApiError(`No se pudo conectar con la API en ${API_URL}.`)
        }
      }
    }
    loadMeta()
    return () => {
      cancelled = true
    }
  }, [])

  // Evaluar automáticamente el primer perfil cuando la API está disponible
  useEffect(() => {
    if (health?.model_loaded && !prediction && !piiError) {
      void runPrediction(PROFILE_PRESETS[0].state)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [health?.model_loaded])

  const derived = useMemo(() => {
    const payload = buildFeaturePayload(form)
    return {
      extMean: payload.EXT_SOURCE_MEAN as number | null,
      creditToGoods: payload.CREDIT_TO_GOODS_RATIO as number | null,
      annuityToCredit: payload.ANNUITY_TO_CREDIT_RATIO as number | null,
    }
  }, [form])

  async function runPrediction(targetForm: FormState) {
    setLoading(true)
    setPiiError(null)
    setApiError(null)
    try {
      const res = await fetch(`${API_URL}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          sk_id_curr: targetForm.sk_id_curr,
          features: buildFeaturePayload(targetForm),
        }),
      })
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}))
        throw new Error(errBody.detail || `Error HTTP ${res.status}`)
      }
      const data: PredictionResponse = await res.json()
      setPrediction(data)
    } catch (err) {
      setApiError(err instanceof Error ? err.message : 'Error al invocar /predict')
    } finally {
      setLoading(false)
    }
  }

  async function runPiiProtectionTest() {
    setLoading(true)
    setActivePreset('pii-test')
    setPrediction(null)
    setApiError(null)
    try {
      const res = await fetch(`${API_URL}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          sk_id_curr: 999999,
          features: {
            ...buildFeaturePayload(form),
            dni: '12345678',
            nombre: 'Juan Perez',
          },
        }),
      })
      const body = await res.json().catch(() => ({}))
      if (res.status === 422) {
        const msg =
          Array.isArray(body.detail) && body.detail[0]?.msg
            ? String(body.detail[0].msg)
            : JSON.stringify(body.detail)
        setPiiError({ status: 422, detail: msg })
      } else {
        setApiError(`Respuesta inesperada: HTTP ${res.status}`)
      }
    } catch (err) {
      setApiError(err instanceof Error ? err.message : 'No se pudo contactar la API')
    } finally {
      setLoading(false)
    }
  }

  function handleSelectPreset(presetId: string) {
    const found = PROFILE_PRESETS.find((p) => p.id === presetId)
    if (!found) return
    setActivePreset(found.id)
    setForm(found.state)
    void runPrediction(found.state)
  }

  function updateField<K extends keyof FormState>(key: K, value: FormState[K]) {
    setActivePreset('custom')
    setForm((prev) => ({ ...prev, [key]: value }))
  }

  const greyLow = prediction?.rango_zona_gris[0] ?? modelInfo?.thresholds.grey_zone_low ?? 0.3584
  const greyHigh = prediction?.rango_zona_gris[1] ?? modelInfo?.thresholds.grey_zone_high ?? 0.5916

  const decisionMeta = useMemo(() => {
    if (!prediction) return null
    switch (prediction.decision) {
      case 'APROBAR_AUTOMATICO':
        return {
          title: 'Aprobación Automática',
          subtitle: 'Riesgo bajo por debajo del umbral inferior de zona gris. Otorgamiento directo.',
          bg: 'bg-emerald-50 border-emerald-200',
          badge: 'bg-emerald-600 text-white',
          text: 'text-emerald-900',
          Icon: CheckCircle2,
        }
      case 'ZONA_GRIS_REVISION_MANUAL':
        return {
          title: 'Zona Gris — Revisión Manual',
          subtitle: 'Score en banda de incertidumbre económica. Derivar a analista de riesgos (α = 0.5).',
          bg: 'bg-amber-50 border-amber-200',
          badge: 'bg-amber-500 text-white',
          text: 'text-amber-900',
          Icon: AlertTriangle,
        }
      default:
        return {
          title: 'Rechazo Automático',
          subtitle: 'Riesgo elevado sobre el umbral superior. Denegación con derecho a explicación SHAP.',
          bg: 'bg-rose-50 border-rose-200',
          badge: 'bg-rose-600 text-white',
          text: 'text-rose-900',
          Icon: XCircle,
        }
    }
  }, [prediction])

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      {/* Header */}
      <header className="bg-slate-900 text-white border-b border-slate-800">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="h-10 w-10 rounded-xl bg-teal-500/15 border border-teal-400/30 flex items-center justify-center text-teal-400">
              <Scale className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-semibold tracking-tight">
                Home Credit Risk Scoring
              </h1>
              <p className="text-xs text-slate-400">
                LightGBM · Calibración Saerens-Elkan · Política Tricotómica · FastAPI
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3 flex-wrap">
            {/* API Status Pill */}
            <div
              className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-medium border ${
                health?.model_loaded
                  ? 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30'
                  : 'bg-rose-500/10 text-rose-300 border-rose-500/30'
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  health?.model_loaded ? 'bg-emerald-400 animate-pulse' : 'bg-rose-400'
                }`}
              />
              {health?.model_loaded
                ? `API Online · ${health.model_version ?? 'v1.0'}`
                : 'API Desconectada'}
            </div>

            <a
              href={`${API_URL}/docs`}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition"
            >
              OpenAPI Docs
              <ExternalLink className="h-3.5 w-3.5" />
            </a>

            <a
              href={REPO_URL}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-teal-600 hover:bg-teal-500 text-white transition"
            >
              GitHub
              <ExternalLink className="h-3.5 w-3.5" />
            </a>
          </div>
        </div>
      </header>

      {/* Main content */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-6">
        {/* Governance notice banner */}
        <div className="rounded-xl bg-amber-50 border border-amber-200 px-4 py-3 flex items-start gap-3 text-xs sm:text-sm text-amber-900">
          <Info className="h-4 w-4 text-amber-600 shrink-0 mt-0.5" />
          <p>
            <strong className="font-semibold">Prototipo académico (CRISP-DM Fase 6):</strong> opera
            exclusivamente con identificador seudonimizado (<code className="font-mono">sk_id_curr</code>,
            Ley N.° 29733) y excluye atributos protegidos. No aprobado para producción real sin
            mitigación de sesgos en proxies socioeconómicos y revisión legal.
          </p>
        </div>

        {/* Presets Row */}
        <section className="space-y-3">
          <div className="flex items-center justify-between flex-wrap gap-2">
            <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-500 flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-teal-600" />
              Perfiles de Prueba Rápida (1 clic)
            </h2>
            <span className="text-xs text-slate-500">
              Las 219 variables secundarias restantes son manejadas nativamente como{' '}
              <code className="font-mono">NaN</code> por LightGBM
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
            {PROFILE_PRESETS.map((preset) => {
              const selected = activePreset === preset.id
              return (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => handleSelectPreset(preset.id)}
                  className={`text-left p-3.5 rounded-xl border transition cursor-pointer ${
                    selected
                      ? 'bg-white border-teal-500 ring-2 ring-teal-500/20 shadow-sm'
                      : 'bg-white border-slate-200 hover:border-slate-300 hover:shadow-xs'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 mb-1.5">
                    <span className="font-semibold text-sm text-slate-900">{preset.label}</span>
                    <span
                      className={`text-[11px] font-semibold px-2 py-0.5 rounded-full border ${preset.badgeColor}`}
                    >
                      {preset.badge}
                    </span>
                  </div>
                  <p className="text-xs text-slate-500 leading-relaxed">{preset.description}</p>
                </button>
              )
            })}

            {/* PII Security Test Button */}
            <button
              type="button"
              onClick={runPiiProtectionTest}
              className={`text-left p-3.5 rounded-xl border transition cursor-pointer ${
                activePreset === 'pii-test'
                  ? 'bg-slate-900 text-white border-slate-900 ring-2 ring-slate-900/20 shadow-sm'
                  : 'bg-white border-slate-200 hover:border-slate-300 hover:shadow-xs'
              }`}
            >
              <div className="flex items-center justify-between gap-2 mb-1.5">
                <span
                  className={`font-semibold text-sm ${
                    activePreset === 'pii-test' ? 'text-white' : 'text-slate-900'
                  }`}
                >
                  Prueba PII (Ley 29733)
                </span>
                <span className="text-[11px] font-semibold px-2 py-0.5 rounded-full border bg-indigo-100 text-indigo-800 border-indigo-200">
                  HTTP 422
                </span>
              </div>
              <p
                className={`text-xs leading-relaxed ${
                  activePreset === 'pii-test' ? 'text-slate-300' : 'text-slate-500'
                }`}
              >
                Envía <code className="font-mono">dni</code> y{' '}
                <code className="font-mono">nombre</code> para verificar el bloqueo automático de
                datos personales.
              </p>
            </button>
          </div>
        </section>

        {/* Two-column workbench */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Left Column: Simulator Form */}
          <form
            onSubmit={(e) => {
              e.preventDefault()
              void runPrediction(form)
            }}
            className="lg:col-span-7 bg-white rounded-2xl border border-slate-200 shadow-xs p-5 sm:p-6 space-y-6"
          >
            <div className="flex items-center justify-between border-b border-slate-100 pb-4">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  Parámetros del Solicitante (Top Variables SHAP)
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Ajusta los controles para simular el impacto en el score y la zona de decisión.
                </p>
              </div>
              <div className="text-right">
                <label className="block text-[11px] font-medium text-slate-500 uppercase">
                  ID Seudonimizado
                </label>
                <input
                  type="number"
                  min={1}
                  value={form.sk_id_curr}
                  onChange={(e) => updateField('sk_id_curr', Number(e.target.value) || 100001)}
                  className="mt-0.5 w-28 text-right font-mono text-sm px-2.5 py-1 rounded-lg border border-slate-200 focus:outline-none focus:ring-2 focus:ring-teal-500"
                />
              </div>
            </div>

            {/* Section 1: External Bureau Scores */}
            <div className="space-y-4">
              <div className="flex items-center justify-between">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  1. Scores de Buró Externo (Mayor peso SHAP)
                </h3>
                <span className="text-xs font-mono text-slate-600 bg-slate-100 px-2 py-0.5 rounded">
                  EXT_SOURCE_MEAN:{' '}
                  {derived.extMean !== null ? derived.extMean.toFixed(3) : 'NaN'}
                </span>
              </div>

              {(
                [
                  ['ext_source_1', 'EXT_SOURCE_1 (Buró 1)'],
                  ['ext_source_2', 'EXT_SOURCE_2 (Buró 2)'],
                  ['ext_source_3', 'EXT_SOURCE_3 (Buró 3)'],
                ] as const
              ).map(([field, label]) => {
                const val = form[field]
                const isMissing = val === null
                return (
                  <div key={field} className="space-y-1.5">
                    <div className="flex items-center justify-between text-xs">
                      <label className="font-medium text-slate-700">{label}</label>
                      <div className="flex items-center gap-3">
                        <label className="inline-flex items-center gap-1.5 text-slate-500 cursor-pointer">
                          <input
                            type="checkbox"
                            checked={isMissing}
                            onChange={(e) => updateField(field, e.target.checked ? null : 0.5)}
                            className="rounded border-slate-300 text-teal-600 focus:ring-teal-500"
                          />
                          Sin dato (NaN)
                        </label>
                        <span className="font-mono font-semibold text-slate-900 w-12 text-right tabular-nums">
                          {isMissing ? 'NaN' : val.toFixed(2)}
                        </span>
                      </div>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.01}
                      disabled={isMissing}
                      value={val ?? 0.5}
                      onChange={(e) => updateField(field, parseFloat(e.target.value))}
                      className="w-full accent-teal-600 disabled:opacity-40"
                    />
                  </div>
                )
              })}
            </div>

            {/* Section 2: Credit Conditions */}
            <div className="space-y-4 pt-2 border-t border-slate-100">
              <div className="flex items-center justify-between flex-wrap gap-2">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  2. Condiciones del Crédito y Ratios Financieros
                </h3>
                <div className="flex gap-2 text-[11px] font-mono">
                  <span className="bg-slate-100 text-slate-700 px-2 py-0.5 rounded">
                    Crédito/Bien:{' '}
                    {derived.creditToGoods !== null ? derived.creditToGoods.toFixed(2) : '—'}
                  </span>
                  <span className="bg-slate-100 text-slate-700 px-2 py-0.5 rounded">
                    Cuota/Crédito:{' '}
                    {derived.annuityToCredit !== null
                      ? `${(derived.annuityToCredit * 100).toFixed(1)}%`
                      : '—'}
                  </span>
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                <div>
                  <label className="block text-xs font-medium text-slate-700 mb-1">
                    Monto Crédito (AMT_CREDIT)
                  </label>
                  <input
                    type="number"
                    min={10000}
                    step={10000}
                    value={form.amt_credit}
                    onChange={(e) => updateField('amt_credit', Number(e.target.value) || 0)}
                    className="w-full font-mono text-sm px-3 py-2 rounded-lg border border-slate-200 focus:outline-none focus:ring-2 focus:ring-teal-500"
                  />
                </div>
                <div>
                  <label className="block text-xs font-medium text-slate-700 mb-1">
                    Precio del Bien (AMT_GOODS)
                  </label>
                  <input
                    type="number"
                    min={10000}
                    step={10000}
                    value={form.amt_goods_price}
                    onChange={(e) => updateField('amt_goods_price', Number(e.target.value) || 0)}
                    className="w-full font-mono text-sm px-3 py-2 rounded-lg border border-slate-200 focus:outline-none focus:ring-2 focus:ring-teal-500"
                  />
                </div>
                <div>
                  <label className="block text-xs font-medium text-slate-700 mb-1">
                    Anualidad / Cuota (AMT_ANNUITY)
                  </label>
                  <input
                    type="number"
                    min={1000}
                    step={1000}
                    value={form.amt_annuity}
                    onChange={(e) => updateField('amt_annuity', Number(e.target.value) || 0)}
                    className="w-full font-mono text-sm px-3 py-2 rounded-lg border border-slate-200 focus:outline-none focus:ring-2 focus:ring-teal-500"
                  />
                </div>
              </div>
            </div>

            {/* Section 3: History & Profile */}
            <div className="space-y-4 pt-2 border-t border-slate-100">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                3. Historial de Pagos y Perfil Laboral
              </h3>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <div>
                  <div className="flex justify-between text-xs mb-1">
                    <label className="font-medium text-slate-700">Edad (años)</label>
                    <span className="font-mono font-semibold tabular-nums">
                      {form.edad_anios} años
                    </span>
                  </div>
                  <input
                    type="range"
                    min={21}
                    max={70}
                    step={1}
                    value={form.edad_anios}
                    onChange={(e) => updateField('edad_anios', Number(e.target.value))}
                    className="w-full accent-teal-600"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs mb-1">
                    <label className="font-medium text-slate-700">
                      Tasa de Cuotas Atrasadas (INST_LATE_RATIO)
                    </label>
                    <span className="font-mono font-semibold tabular-nums">
                      {(form.inst_late_ratio * 100).toFixed(0)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.01}
                    value={form.inst_late_ratio}
                    onChange={(e) => updateField('inst_late_ratio', parseFloat(e.target.value))}
                    className="w-full accent-teal-600"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs mb-1">
                    <label className="font-medium text-slate-700">
                      Ratio Deuda Buró (BUREAU_DEBT_RATIO)
                    </label>
                    <span className="font-mono font-semibold tabular-nums">
                      {(form.bureau_debt_ratio_mean * 100).toFixed(0)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1.2}
                    step={0.02}
                    value={form.bureau_debt_ratio_mean}
                    onChange={(e) =>
                      updateField('bureau_debt_ratio_mean', parseFloat(e.target.value))
                    }
                    className="w-full accent-teal-600"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs mb-1">
                    <label className="font-medium text-slate-700">
                      Plazo Promedio Previo (meses)
                    </label>
                    <span className="font-mono font-semibold tabular-nums">
                      {form.prev_cnt_payment_mean} m
                    </span>
                  </div>
                  <input
                    type="range"
                    min={3}
                    max={60}
                    step={1}
                    value={form.prev_cnt_payment_mean}
                    onChange={(e) => updateField('prev_cnt_payment_mean', Number(e.target.value))}
                    className="w-full accent-teal-600"
                  />
                </div>

                <div>
                  <label className="block text-xs font-medium text-slate-700 mb-1">
                    Sector / Organización (ORGANIZATION_TYPE)
                  </label>
                  <select
                    value={form.organization_type}
                    onChange={(e) => updateField('organization_type', e.target.value)}
                    className="w-full text-sm px-3 py-2 rounded-lg border border-slate-200 bg-white focus:outline-none focus:ring-2 focus:ring-teal-500"
                  >
                    {ORGANIZATION_OPTIONS.map((org) => (
                      <option key={org} value={org}>
                        {org}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="block text-xs font-medium text-slate-700 mb-1">
                    Macro-Ocupación (OCCUPATION_GROUP)
                  </label>
                  <select
                    value={form.occupation_group}
                    onChange={(e) => updateField('occupation_group', e.target.value)}
                    className="w-full text-sm px-3 py-2 rounded-lg border border-slate-200 bg-white focus:outline-none focus:ring-2 focus:ring-teal-500"
                  >
                    {OCCUPATION_OPTIONS.map((opt) => (
                      <option key={opt.value} value={opt.value}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
            </div>

            <button
              type="submit"
              disabled={loading}
              className="w-full inline-flex items-center justify-center gap-2 py-3 px-4 rounded-xl bg-teal-600 hover:bg-teal-700 disabled:opacity-60 text-white font-semibold text-sm shadow-xs transition cursor-pointer"
            >
              {loading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Evaluando con LightGBM...
                </>
              ) : (
                <>
                  <Play className="h-4 w-4" />
                  Evaluar Riesgo Crediticio
                </>
              )}
            </button>
          </form>

          {/* Right Column: Diagnostic Results */}
          <div className="lg:col-span-5 space-y-5 lg:sticky lg:top-6">
            {apiError && (
              <div className="rounded-2xl bg-rose-50 border border-rose-200 p-4 flex items-start gap-3 text-sm text-rose-800">
                <ShieldAlert className="h-5 w-5 text-rose-600 shrink-0 mt-0.5" />
                <div>
                  <p className="font-semibold">Error de conexión con el servicio</p>
                  <p className="text-xs mt-1">{apiError}</p>
                </div>
              </div>
            )}

            {/* PII 422 Response Card */}
            {piiError && (
              <div className="rounded-2xl bg-indigo-50 border border-indigo-200 p-5 space-y-3">
                <div className="flex items-center gap-2.5">
                  <ShieldCheck className="h-6 w-6 text-indigo-600" />
                  <div>
                    <span className="inline-block text-[11px] font-bold uppercase tracking-wider bg-indigo-600 text-white px-2 py-0.5 rounded">
                      HTTP {piiError.status} · Bloqueo Activo
                    </span>
                    <h3 className="text-base font-bold text-indigo-950 mt-1">
                      Protección de Datos Personales Verificada
                    </h3>
                  </div>
                </div>
                <p className="text-xs text-indigo-900 bg-white/80 border border-indigo-100 rounded-lg p-3 font-mono">
                  {piiError.detail}
                </p>
                <p className="text-xs text-indigo-800">
                  El validador Pydantic v2 del microservicio rechazó la solicitud antes de llegar al
                  modelo y no escribió ningún dato personal en los logs del servidor.
                </p>
              </div>
            )}

            {/* Main Prediction Card */}
            {prediction && decisionMeta && (
              <div className="bg-white rounded-2xl border border-slate-200 shadow-xs overflow-hidden">
                {/* Decision Banner */}
                <div className={`p-5 border-b ${decisionMeta.bg}`}>
                  <div className="flex items-start justify-between gap-3">
                    <div className="flex items-start gap-3">
                      <decisionMeta.Icon className={`h-6 w-6 shrink-0 mt-0.5 ${decisionMeta.text}`} />
                      <div>
                        <span
                          className={`inline-block text-[11px] font-semibold px-2.5 py-0.5 rounded-full ${decisionMeta.badge}`}
                        >
                          {prediction.decision}
                        </span>
                        <h3 className={`text-lg font-bold mt-1.5 ${decisionMeta.text}`}>
                          {decisionMeta.title}
                        </h3>
                        <p className="text-xs text-slate-700 mt-1 leading-relaxed">
                          {decisionMeta.subtitle}
                        </p>
                      </div>
                    </div>
                  </div>
                </div>

                {/* Probability Gauge */}
                <div className="p-5 space-y-5">
                  <div className="space-y-2">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-slate-600">
                        Posición en Política Tricotómica (Score raw)
                      </span>
                      <span className="font-mono font-bold text-slate-900 tabular-nums">
                        {(prediction.probabilidad_impago * 100).toFixed(2)}%
                      </span>
                    </div>

                    <div className="relative h-4 rounded-full overflow-hidden flex bg-slate-100 border border-slate-200">
                      <div
                        style={{ width: `${greyLow * 100}%` }}
                        className="bg-emerald-400/80 h-full"
                        title={`Aprobar (< ${(greyLow * 100).toFixed(2)}%)`}
                      />
                      <div
                        style={{ width: `${(greyHigh - greyLow) * 100}%` }}
                        className="bg-amber-400/85 h-full"
                        title={`Zona Gris (${(greyLow * 100).toFixed(2)}% - ${(greyHigh * 100).toFixed(2)}%)`}
                      />
                      <div
                        style={{ width: `${(1 - greyHigh) * 100}%` }}
                        className="bg-rose-400/85 h-full"
                        title={`Rechazar (> ${(greyHigh * 100).toFixed(2)}%)`}
                      />
                      {/* Score Marker */}
                      <div
                        style={{
                          left: `calc(${Math.min(Math.max(prediction.probabilidad_impago * 100, 1), 99)}% - 3px)`,
                        }}
                        className="absolute top-0 bottom-0 w-1.5 bg-slate-900 rounded-full shadow-md transition-all duration-300"
                      />
                    </div>

                    <div className="flex justify-between text-[10px] font-mono text-slate-500">
                      <span>0%</span>
                      <span>{(greyLow * 100).toFixed(1)}%</span>
                      <span>{(greyHigh * 100).toFixed(1)}%</span>
                      <span>100%</span>
                    </div>
                  </div>

                  {/* Key Metric Tiles */}
                  <div className="grid grid-cols-2 gap-3">
                    <div className="rounded-xl bg-slate-50 border border-slate-200/80 p-3.5">
                      <span className="text-[11px] font-medium text-slate-500 block">
                        PD Calibrada (Saerens-Elkan)
                      </span>
                      <span className="text-2xl font-bold font-mono text-teal-700 tabular-nums mt-0.5 block">
                        {(prediction.probabilidad_default_calibrada * 100).toFixed(2)}%
                      </span>
                      <span className="text-[11px] text-slate-500">
                        Probabilidad real estimada
                      </span>
                    </div>

                    <div className="rounded-xl bg-slate-50 border border-slate-200/80 p-3.5">
                      <span className="text-[11px] font-medium text-slate-500 block">
                        Score Raw LightGBM
                      </span>
                      <span className="text-2xl font-bold font-mono text-slate-900 tabular-nums mt-0.5 block">
                        {prediction.probabilidad_impago.toFixed(4)}
                      </span>
                      <span className="text-[11px] text-slate-500">
                        Umbral óptimo: {prediction.umbral_optimo_costo}
                      </span>
                    </div>
                  </div>

                  {/* Latency & Metadata strip */}
                  <div className="flex items-center justify-between text-xs text-slate-500 pt-2 border-t border-slate-100">
                    <span className="inline-flex items-center gap-1.5">
                      <Clock className="h-3.5 w-3.5 text-slate-400" />
                      Latencia servidor:{' '}
                      <strong className="font-mono text-slate-700">
                        {prediction.latencia_ms.toFixed(1)} ms
                      </strong>
                    </span>
                    <span className="font-mono text-[11px] text-slate-500">
                      {prediction.version_modelo}
                    </span>
                  </div>
                </div>
              </div>
            )}

            {/* Top-5 Model Drivers */}
            {prediction && prediction.top_factores_modelo.length > 0 && (
              <div className="bg-white rounded-2xl border border-slate-200 shadow-xs p-5 space-y-3">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 flex items-center gap-2">
                  <BarChart3 className="h-4 w-4 text-teal-600" />
                  Top-5 Impulsores Globales del Modelo (Gain %)
                </h3>
                <div className="space-y-2.5">
                  {prediction.top_factores_modelo.map((feat) => {
                    const maxGain = prediction.top_factores_modelo[0]?.gain_pct || 15
                    const pct = Math.min((feat.gain_pct / maxGain) * 100, 100)
                    return (
                      <div key={feat.variable} className="space-y-1">
                        <div className="flex justify-between text-xs">
                          <span className="font-mono text-slate-700">{feat.variable}</span>
                          <span className="font-mono font-semibold text-slate-900 tabular-nums">
                            {feat.gain_pct.toFixed(2)}%
                          </span>
                        </div>
                        <div className="h-1.5 rounded-full bg-slate-100 overflow-hidden">
                          <div
                            style={{ width: `${pct}%` }}
                            className="h-full rounded-full bg-teal-600"
                          />
                        </div>
                      </div>
                    )
                  })}
                </div>
              </div>
            )}

            {/* Model Card Summary */}
            {modelInfo && (
              <div className="bg-white rounded-2xl border border-slate-200 shadow-xs p-5 space-y-3">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500 flex items-center gap-2">
                  <Activity className="h-4 w-4 text-teal-600" />
                  Métricas Certificadas y Gobernanza
                </h3>
                <div className="grid grid-cols-3 gap-2 text-center">
                  <div className="rounded-lg bg-slate-50 p-2 border border-slate-100">
                    <div className="text-[10px] text-slate-500 uppercase">ROC-AUC</div>
                    <div className="font-mono font-bold text-sm text-slate-900">
                      {modelInfo.validation_metrics.roc_auc.toFixed(4)}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-2 border border-slate-100">
                    <div className="text-[10px] text-slate-500 uppercase">KS Stat</div>
                    <div className="font-mono font-bold text-sm text-slate-900">
                      {modelInfo.validation_metrics.ks.toFixed(4)}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-2 border border-slate-100">
                    <div className="text-[10px] text-slate-500 uppercase">Features</div>
                    <div className="font-mono font-bold text-sm text-slate-900">
                      {modelInfo.n_features}
                    </div>
                  </div>
                </div>
                <div className="text-[11px] text-slate-500 space-y-1 pt-1">
                  <p>
                    <strong className="text-slate-700">Variables protegidas excluidas:</strong>{' '}
                    <span className="font-mono">
                      {modelInfo.protected_excluded_features.join(', ')}
                    </span>
                  </p>
                </div>
              </div>
            )}
          </div>
        </div>
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-200 bg-white py-4 mt-8">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
          <span>
            Sistema Predictivo de Riesgo Crediticio — Home Credit (Grupo 12 · UNMSM FISI)
          </span>
          <span>FastAPI + LightGBM + React/Vite (Vercel Ready)</span>
        </div>
      </footer>
    </div>
  )
}
