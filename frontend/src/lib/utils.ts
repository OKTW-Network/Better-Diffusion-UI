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

const MIN_DIM = 256
const MAX_DIM = 2048
const MIN_RATIO = MIN_DIM / MAX_DIM
const MAX_RATIO = MAX_DIM / MIN_DIM

export function clampDimension(n: number, multiple = 8): number {
  const clamped = Math.min(MAX_DIM, Math.max(MIN_DIM, Number.isFinite(n) ? n : 1024))
  return Math.round(clamped / multiple) * multiple
}

function safeAspectRatio(ratio: number): number {
  if (!Number.isFinite(ratio) || ratio <= 0) return 1
  return Math.min(MAX_RATIO, Math.max(MIN_RATIO, ratio))
}

export function lockedDimensionBounds(ratio: number, multiple = 8) {
  const r = safeAspectRatio(ratio)
  return {
    minWidth: clampDimension(MIN_DIM * r, multiple),
    maxWidth: clampDimension(MAX_DIM * r, multiple),
    minHeight: clampDimension(MIN_DIM / r, multiple),
    maxHeight: clampDimension(MAX_DIM / r, multiple),
  }
}

export function scaleLockedDimensions(
  axis: 'width' | 'height',
  value: number,
  ratio: number,
  multiple = 8,
): { width: number; height: number } {
  const r = safeAspectRatio(ratio)
  const bounds = lockedDimensionBounds(r, multiple)
  const v = Number.isFinite(value) ? value : 1024
  if (axis === 'width') {
    const width = clampDimension(Math.min(bounds.maxWidth, Math.max(bounds.minWidth, v)), multiple)
    return { width, height: clampDimension(width / r, multiple) }
  }
  const height = clampDimension(Math.min(bounds.maxHeight, Math.max(bounds.minHeight, v)), multiple)
  return { width: clampDimension(height * r, multiple), height }
}
