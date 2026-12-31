import type { GpuInfo, SystemSettings, VramEstimate, VramRequest } from '../api/client.ts'
import { cleanComponents, type GenerationSettings } from './generation.ts'
import type { ProfileDiffEntry, ProfileFieldKey } from './profiles.ts'
import { formatBytes } from './utils.ts'

export const VRAM_STAGES = [
  ['encoding', 'stageEncoding'],
  ['generating', 'stageGenerating'],
  ['finishing', 'stageFinishing'],
] as const

export type VramStage = (typeof VRAM_STAGES)[number][0]
export type VramLevel = 'unknown' | 'ok' | 'near' | 'over'

export function vramLevelOf(used: number, total: number): VramLevel {
  if (!total) return 'unknown'
  if (used > total) return 'over'
  return used > total * 0.9 ? 'near' : 'ok'
}

export function peakVram(estimate: VramEstimate): number {
  return Math.max(estimate.encoding, estimate.generating, estimate.finishing)
}

export function buildVramRequest(
  params: GenerationSettings,
  settingsOverride?: SystemSettings,
): VramRequest {
  return {
    architecture: params.architecture,
    components: cleanComponents(params.components),
    loras: params.loras?.map((l) => l.file),
    width: params.width,
    height: params.height,
    cfg: params.cfg,
    slg_layers: params.slg_layers,
    slg_scale: params.slg_scale,
    batch_size: params.batch_size ?? 1,
    cache: params.cache,
    ...(settingsOverride ? { settings: settingsOverride } : {}),
  }
}

/** Matches backend schemas.pick_gpu: configured index when valid, else largest discrete GPU. */
export function pickGpu(
  wanted: number | null | undefined,
  gpus: readonly GpuInfo[] | undefined,
): GpuInfo | undefined {
  if (!gpus?.length) return undefined
  if (wanted != null && wanted >= 0 && wanted < gpus.length) {
    return gpus.find((g) => g.index === wanted) ?? gpus[wanted]
  }
  return gpus.reduce((best, g) => {
    const gDiscrete = !g.integrated
    const bestDiscrete = !best.integrated
    if (gDiscrete !== bestDiscrete) return gDiscrete ? g : best
    return g.memory > best.memory ? g : best
  })
}

export const MEMORY_AFFECTING_FIELDS: ReadonlySet<ProfileFieldKey> = new Set([
  'base_model',
  'loras',
  'dimensions',
  'cfg',
  'skip_layers',
  'cache',
  'batch_size',
  'cpu_offload',
  'vae_tiling',
  'compute_dtype',
  'vae_dtype',
  'quant_matmul',
  'lora_fuse',
  'device_index',
])

export function hasMemoryAffectingChanges(entries: readonly Pick<ProfileDiffEntry, 'field'>[]): boolean {
  return entries.some((e) => MEMORY_AFFECTING_FIELDS.has(e.field))
}

export function shouldShowVramPreview(
  before: VramEstimate | null | undefined,
  after: VramEstimate | null | undefined,
  beforeTotal: number,
  afterTotal: number,
): boolean {
  if (!after) return false
  if (!before) return true
  const changed =
    before.encoding !== after.encoding ||
    before.generating !== after.generating ||
    before.finishing !== after.finishing ||
    before.ram !== after.ram ||
    beforeTotal !== afterTotal
  if (changed) return true
  const peakLevel = vramLevelOf(peakVram(after), afterTotal)
  const ramLevel = vramLevelOf(after.ram, after.ram_total)
  return peakLevel === 'near' || peakLevel === 'over' || ramLevel === 'near' || ramLevel === 'over'
}

export function formatBytesDelta(delta: number): string {
  if (delta === 0) return '0 MB'
  const sign = delta > 0 ? '+' : '−'
  if (Math.abs(delta) < 2 ** 19) return `${sign}<1 MB`
  return `${sign}${formatBytes(Math.abs(delta))}`
}
