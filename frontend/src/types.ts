export interface HealthResponse {
  status: string
  service: string
  phase: string
  model_loaded: boolean
  model_name: string | null
  model_version: string | null
  loaded_at: string | null
  advertencia_gobernanza: string
}

export interface FeatureGain {
  variable: string
  gain_pct: number
}

export interface ModelInfoResponse {
  model_name: string
  model_version: string
  model_hash_sha256: string | null
  algorithm: string
  phase: string
  n_features: number
  n_numerical: number
  n_categorical: number
  protected_excluded_features: string[]
  thresholds: {
    standard_050: number
    optimal_oof_raw: number
    optimal_oof_calibrated_pd: number
    theoretical_pd: number
    grey_zone_low: number
    grey_zone_high: number
  }
  validation_metrics: {
    roc_auc: number
    pr_auc: number
    ks: number
    mcc: number
    cost_per_applicant_pen: number
  }
  policy_metrics_val?: {
    approval_rate?: number
    grey_rate?: number
    rejection_rate?: number
    automation_rate?: number
    cost_per_applicant_pen?: number
  }
  top_10_features_gain: FeatureGain[]
  advertencia_gobernanza: string
}

export interface PredictionResponse {
  sk_id_curr: number
  probabilidad_impago: number
  probabilidad_default_calibrada: number
  decision: 'APROBAR_AUTOMATICO' | 'ZONA_GRIS_REVISION_MANUAL' | 'RECHAZAR_AUTOMATICO' | string
  requiere_revision_manual: boolean
  umbral_optimo_costo: number
  rango_zona_gris: [number, number]
  modelo_utilizado: string
  version_modelo: string
  top_factores_modelo: FeatureGain[]
  latencia_ms: number
}

export interface FormState {
  sk_id_curr: number
  ext_source_1: number | null
  ext_source_2: number | null
  ext_source_3: number | null
  amt_credit: number
  amt_goods_price: number
  amt_annuity: number
  edad_anios: number
  inst_late_ratio: number
  bureau_debt_ratio_mean: number
  prev_cnt_payment_mean: number
  organization_type: string
  occupation_group: string
}
