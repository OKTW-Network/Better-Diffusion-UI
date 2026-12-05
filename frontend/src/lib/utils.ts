import type { ArchitectureInfo } from '@/api/client'

export { cn } from 'cn'

export function availableSamplers(
  arch: ArchitectureInfo | undefined,
  prediction: string | null | undefined,
): string[] {
  const samplers = arch?.samplers ?? []
  const unsupported = prediction === 'v_prediction' ? (arch?.v_pred_unsupported_samplers ?? []) : []
  return samplers.filter((s) => !unsupported.includes(s))
}

export function availableSchedules(
  arch: ArchitectureInfo | undefined,
  sampler: string | null | undefined,
  prediction: string | null | undefined,
): string[] {
  const schedules = (sampler && arch?.schedulers?.[sampler]) || []
  const unsupported = prediction === 'v_prediction' ? (arch?.v_pred_unsupported_schedules ?? []) : []
  return schedules.filter((s) => !unsupported.includes(s))
}

const MAX_SEED = 2n ** 64n - 1n

export function clampSeed(digits: string): string {
  let n = BigInt(digits)
  while (n > MAX_SEED) n /= 10n
  return String(n)
}

export function clampDimension(n: number, multiple = 8): number {
  const clamped = Math.min(2048, Math.max(256, Number.isFinite(n) ? n : 1024))
  return Math.round(clamped / multiple) * multiple
}
