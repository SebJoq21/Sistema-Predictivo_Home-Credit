import type { FormState } from './types'

export interface ProfilePreset {
  id: string
  label: string
  badge: string
  badgeColor: string
  description: string
  state: FormState
}

export const OCCUPATION_OPTIONS: { value: string; label: string }[] = [
  { value: 'professional', label: 'Profesional / Técnico (professional)' },
  { value: 'management', label: 'Directivo / Gerencial (management)' },
  { value: 'office', label: 'Administrativo / Oficina (office)' },
  { value: 'sales', label: 'Comercial / Ventas (sales)' },
  { value: 'service', label: 'Servicios / Seguridad (service)' },
  { value: 'manual', label: 'Operativo / Manual (manual)' },
  { value: 'unknown', label: 'No especificado (unknown)' },
]

export const ORGANIZATION_OPTIONS: string[] = [
  'Bank',
  'Business Entity Type 1',
  'Business Entity Type 2',
  'Business Entity Type 3',
  'Construction',
  'Government',
  'Industry: type 1',
  'Industry: type 4',
  'Medicine',
  'Military',
  'Police',
  'School',
  'Self-employed',
  'Trade: type 7',
  'Transport: type 4',
  'University',
  'XNA',
]

export const PROFILE_PRESETS: ProfilePreset[] = [
  {
    id: 'low-risk',
    label: 'Bajo Riesgo',
    badge: 'Aprobar',
    badgeColor: 'bg-emerald-100 text-emerald-800 border-emerald-200',
    description: 'Perfil real (ID 396899): buenos scores externos, 0% atrasos en cuotas y bajo endeudamiento.',
    state: {
      sk_id_curr: 396899,
      ext_source_1: 0.72,
      ext_source_2: 0.68,
      ext_source_3: 0.65,
      amt_credit: 600000,
      amt_goods_price: 580000,
      amt_annuity: 24000,
      edad_anios: 42,
      inst_late_ratio: 0.0,
      bureau_debt_ratio_mean: 0.12,
      prev_cnt_payment_mean: 8,
      organization_type: 'Bank',
      occupation_group: 'professional',
    },
  },
  {
    id: 'grey-zone',
    label: 'Caso Límite',
    badge: 'Zona Gris',
    badgeColor: 'bg-amber-100 text-amber-800 border-amber-200',
    description: 'Perfil real (ID 345558): scores intermedios y leve morosidad previa; requiere analista.',
    state: {
      sk_id_curr: 345558,
      ext_source_1: null,
      ext_source_2: 0.42,
      ext_source_3: 0.48,
      amt_credit: 350000,
      amt_goods_price: 300000,
      amt_annuity: 21500,
      edad_anios: 38,
      inst_late_ratio: 0.08,
      bureau_debt_ratio_mean: 0.35,
      prev_cnt_payment_mean: 12,
      organization_type: 'Government',
      occupation_group: 'office',
    },
  },
  {
    id: 'high-risk',
    label: 'Alto Riesgo',
    badge: 'Rechazar',
    badgeColor: 'bg-rose-100 text-rose-800 border-rose-200',
    description: 'Perfil real (ID 220127): scores externos muy bajos, alto ratio crédito/bien y atrasos frecuentes.',
    state: {
      sk_id_curr: 220127,
      ext_source_1: 0.18,
      ext_source_2: 0.08,
      ext_source_3: 0.19,
      amt_credit: 420000,
      amt_goods_price: 310000,
      amt_annuity: 31000,
      edad_anios: 25,
      inst_late_ratio: 0.35,
      bureau_debt_ratio_mean: 0.78,
      prev_cnt_payment_mean: 24,
      organization_type: 'Construction',
      occupation_group: 'manual',
    },
  },
]

export function buildFeaturePayload(form: FormState): Record<string, number | string | null> {
  const extVals = [form.ext_source_1, form.ext_source_2, form.ext_source_3].filter(
    (v): v is number => v !== null && !Number.isNaN(v),
  )

  const extMean = extVals.length > 0 ? extVals.reduce((a, b) => a + b, 0) / extVals.length : null
  const extMax = extVals.length > 0 ? Math.max(...extVals) : null
  const extMin = extVals.length > 0 ? Math.min(...extVals) : null
  const extProd =
    extVals.length > 0
      ? (form.ext_source_1 ?? 0.5) * (form.ext_source_2 ?? 0.5) * (form.ext_source_3 ?? 0.5)
      : null
  const extStd =
    extVals.length > 1 && extMean !== null
      ? Math.sqrt(extVals.reduce((acc, v) => acc + (v - extMean) ** 2, 0) / extVals.length)
      : null

  const creditToGoods = form.amt_goods_price > 0 ? form.amt_credit / form.amt_goods_price : null
  const annuityToCredit = form.amt_credit > 0 ? form.amt_annuity / form.amt_credit : null
  const daysBirth = Math.round(-form.edad_anios * 365.25)

  return {
    EXT_SOURCE_1: form.ext_source_1,
    EXT_SOURCE_2: form.ext_source_2,
    EXT_SOURCE_3: form.ext_source_3,
    EXT_SOURCE_MEAN: extMean,
    EXT_SOURCE_MAX: extMax,
    EXT_SOURCE_MIN: extMin,
    EXT_SOURCE_PROD: extProd,
    EXT_SOURCE_STD: extStd,
    AMT_CREDIT: form.amt_credit,
    AMT_GOODS_PRICE: form.amt_goods_price,
    AMT_ANNUITY: form.amt_annuity,
    CREDIT_TO_GOODS_RATIO: creditToGoods,
    ANNUITY_TO_CREDIT_RATIO: annuityToCredit,
    EDAD_ANIOS: form.edad_anios,
    DAYS_BIRTH: daysBirth,
    INST_LATE_RATIO: form.inst_late_ratio,
    BUREAU_DEBT_RATIO_MEAN: form.bureau_debt_ratio_mean,
    PREV_CNT_PAYMENT_MEAN: form.prev_cnt_payment_mean,
    ORGANIZATION_TYPE: form.organization_type,
    OCCUPATION_GROUP: form.occupation_group,
  }
}
