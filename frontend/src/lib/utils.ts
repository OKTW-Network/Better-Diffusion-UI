import type { ArchitectureInfo, GenerateParams } from '@/api/client'

export { cn } from 'cn'

/** Below 1, Anima and MOSS steer toward the negative prompt; the other architectures skip it. */
export function ignoresNegativePrompt(
  architecture: GenerateParams['architecture'],
  cfg: number,
): boolean {
  const guidesBelowOne = ['anima', 'anima_3_8b', 'moss_image'].includes(architecture)
  return cfg === 1 || (cfg < 1 && !guidesBelowOne)
}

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

/** `max` is the architecture's max_dimension. */
export function clampDimension(n: number, multiple = 8, max = MAX_DIM): number {
  const clamped = Math.min(max, Math.max(MIN_DIM, Number.isFinite(n) ? n : 1024))
  return Math.round(clamped / multiple) * multiple
}

function safeAspectRatio(ratio: number, max: number): number {
  if (!Number.isFinite(ratio) || ratio <= 0) return 1
  return Math.min(max / MIN_DIM, Math.max(MIN_DIM / max, ratio))
}

const floorTo = (n: number, multiple: number) => Math.floor(n / multiple) * multiple

/** The largest side allowed next to `other` under max_dimension `max` and max_area `maxArea`. */
export function maxSide(other: number, multiple = 8, max = MAX_DIM, maxArea?: number | null): number {
  return Math.min(max, floorTo((maxArea ?? Infinity) / other, multiple))
}

/** `maxArea` is the architecture's max_area. */
export function lockedDimensionBounds(ratio: number, multiple = 8, max = MAX_DIM, maxArea?: number | null) {
  const r = safeAspectRatio(ratio, max)
  const area = maxArea ?? Infinity
  return {
    minWidth: clampDimension(MIN_DIM * r, multiple, max),
    maxWidth: Math.min(clampDimension(max * r, multiple, max), floorTo(Math.sqrt(area * r), multiple)),
    minHeight: clampDimension(MIN_DIM / r, multiple, max),
    maxHeight: Math.min(clampDimension(max / r, multiple, max), floorTo(Math.sqrt(area / r), multiple)),
  }
}

export function scaleLockedDimensions(
  axis: 'width' | 'height',
  value: number,
  ratio: number,
  multiple = 8,
  max = MAX_DIM,
  maxArea?: number | null,
): { width: number; height: number } {
  const r = safeAspectRatio(ratio, max)
  const bounds = lockedDimensionBounds(r, multiple, max, maxArea)
  const area = maxArea ?? Infinity
  const v = Number.isFinite(value) ? value : 1024
  // Rounding the derived side up can still overshoot max_area by a sliver: step the driven side down until it fits
  if (axis === 'width') {
    let width = clampDimension(Math.min(bounds.maxWidth, Math.max(bounds.minWidth, v)), multiple, max)
    while (width > MIN_DIM && width * clampDimension(width / r, multiple, max) > area) width -= multiple
    return { width, height: clampDimension(width / r, multiple, max) }
  }
  let height = clampDimension(Math.min(bounds.maxHeight, Math.max(bounds.minHeight, v)), multiple, max)
  while (height > MIN_DIM && height * clampDimension(height * r, multiple, max) > area) height -= multiple
  return { width: clampDimension(height * r, multiple, max), height }
}

export interface SizePreset {
  label: string
  w: number
  h: number
  ratio: number
}

export const SIZE_PRESETS: readonly SizePreset[] = [
  { label: '1:1', w: 1024, h: 1024, ratio: 1 },
  { label: '2:3', w: 832, h: 1216, ratio: 2 / 3 },
  { label: '3:2', w: 1216, h: 832, ratio: 3 / 2 },
  { label: '3:4', w: 896, h: 1152, ratio: 3 / 4 },
  { label: '9:16', w: 768, h: 1344, ratio: 9 / 16 },
  { label: '16:9', w: 1344, h: 768, ratio: 16 / 9 },
]

export function matchesSizePreset(
  preset: SizePreset,
  width: number,
  height: number,
  multiple = 8,
): boolean {
  if (width <= 0 || height <= 0) return false
  if (width === preset.w && height === preset.h) return true
  return (
    Math.round(width / preset.ratio / multiple) * multiple === height ||
    Math.round((height * preset.ratio) / multiple) * multiple === width
  )
}

/** The architecture's own size presets, or the 1024-pixel ones. */
export function sizePresetsFor(arch: ArchitectureInfo | undefined): readonly SizePreset[] {
  const own = arch?.size_presets
  if (!own?.length) return SIZE_PRESETS
  return own.map((p) => ({ label: p.label, w: p.width, h: p.height, ratio: p.width / p.height }))
}

export function resolveAspectRatio(
  width: number,
  height: number,
  multiple = 8,
  presets: readonly SizePreset[] = SIZE_PRESETS,
): number {
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) return 1
  const preset = presets.find((p) => matchesSizePreset(p, width, height, multiple))
  if (preset) return preset.ratio
  const swapped = presets.find((p) => matchesSizePreset(p, height, width, multiple))
  if (swapped) return 1 / swapped.ratio
  return width / height
}
