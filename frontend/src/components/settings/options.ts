import type { TFunction } from 'i18next'
import type { CpuOffloadMode, HealthInfo, Precision, SamplingOptions } from '@/api/client'
import type { Locale } from '@/locales/en'

export const CPU_OFFLOAD_OPTIONS = [
  { value: 'off', label: 'offloadOff', description: 'offloadOffDesc' },
  { value: 'model', label: 'offloadModel', description: 'offloadModelDesc' },
  { value: 'streaming', label: 'offloadStreaming', description: 'offloadStreamingDesc' },
  { value: 'sequential', label: 'offloadSequential', description: 'offloadSequentialDesc' },
] as const satisfies ReadonlyArray<{
  value: CpuOffloadMode
  label: keyof Locale
  description: keyof Locale
}>

export const CPU_OFFLOAD_LABEL_BY_MODE = Object.fromEntries(
  CPU_OFFLOAD_OPTIONS.map((opt) => [opt.value, opt.label]),
) as Record<CpuOffloadMode, keyof Locale>

export const PRECISION_SETTINGS = [
  { key: 'compute_dtype', label: 'computePrecision', description: 'computePrecisionDesc' },
  { key: 'vae_dtype', label: 'vaePrecision', description: 'vaePrecisionDesc' },
] as const

export function getPrecisionItems(t: TFunction): { value: Precision; label: string }[] {
  return [
    { value: 'auto', label: t('auto') },
    { value: 'bf16', label: 'bf16' },
    { value: 'fp16', label: 'fp16' },
    { value: 'fp32', label: 'fp32' },
  ]
}

export function getPredictionItems(
  t: TFunction,
): ReadonlyArray<{ value: NonNullable<SamplingOptions['prediction']>; label: string }> {
  return [
    { value: 'auto', label: t('predictionAuto') },
    { value: 'epsilon', label: 'Epsilon' },
    { value: 'v_prediction', label: 'V-Prediction' },
  ]
}

export function getGpuOptions(
  deviceInfo: HealthInfo | undefined,
  t: TFunction,
  fallbackIndex?: number | null,
): { value: string; label: string }[] {
  const options = [
    { value: 'auto', label: t('auto') },
    ...(deviceInfo?.gpus ?? []).map((g) => ({
      value: String(g.index),
      label: `${g.index}: ${g.name} (${(g.memory / 2 ** 30).toFixed(0)} GB${g.integrated ? `, ${t('integrated')}` : ''})`,
    })),
  ]
  if (fallbackIndex != null && !options.some((o) => o.value === String(fallbackIndex))) {
    options.push({ value: String(fallbackIndex), label: `GPU ${fallbackIndex}` })
  }
  return options
}
