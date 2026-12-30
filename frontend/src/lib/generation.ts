import {
  SAMPLING_OPTION_KEYS,
  type ArchitectureInfo,
  type ArchitectureVariant,
  type CacheOptions,
  type GenerateParams,
  type ImageMeta,
  type Job,
  type ModelsCatalog,
  type SamplingOptions,
} from '../api/client.ts'

export type GenerationSettings = Omit<GenerateParams, 'prompt' | 'negative_prompt'>

export function activeVariantOf(
  arch: Partial<Pick<ArchitectureInfo, 'variants'>> | undefined,
  variantId: string | null | undefined,
): ArchitectureVariant | undefined {
  const variants = arch?.variants
  if (!variants?.length) return undefined
  return (variantId ? variants.find((v) => v.id === variantId) : undefined) ?? variants[0]
}

export const resolvedVariantId = (
  arch: Partial<Pick<ArchitectureInfo, 'variants'>> | undefined,
  variantId: string | null | undefined,
): string | null => activeVariantOf(arch, variantId)?.id ?? null

export const isValidVariantForArch = (
  arch: Partial<Pick<ArchitectureInfo, 'variants'>> | undefined,
  variantId: string | null | undefined,
): boolean => variantId == null || Boolean(arch?.variants?.some((v) => v.id === variantId))

export function effectiveDefaults(
  arch: ArchitectureInfo | undefined,
  variantId?: string | null,
): SamplingOptions {
  return activeVariantOf(arch, variantId)?.defaults ?? arch?.defaults ?? {}
}

export function effectiveCaches(
  arch: ArchitectureInfo | undefined,
  variantId?: string | null,
): CacheOptions[] {
  return activeVariantOf(arch, variantId)?.caches ?? arch?.caches ?? []
}

export function effectiveDefaultSampler(
  arch: ArchitectureInfo | undefined,
  variantId?: string | null,
): string | null {
  return activeVariantOf(arch, variantId)?.default_sampler ?? arch?.default_sampler ?? null
}

export function ignoresNegativePrompt(
  arch: Pick<ArchitectureInfo, 'negative_guides_below_one'> | undefined,
  cfg: number,
): boolean {
  return cfg === 1 || (cfg < 1 && arch?.negative_guides_below_one === false)
}

export function availableSamplers(
  arch: ArchitectureInfo | undefined,
  prediction: string | null | undefined,
): string[] {
  const samplers = arch?.samplers ?? []
  const unsupported = prediction === 'v_prediction' ? (arch?.v_pred_unsupported_samplers ?? []) : []
  return samplers.filter((s) => !unsupported.includes(s))
}

/** Samplers that add new noise between steps; test_frontend_contract.py checks the list against the real ones. */
export const SDE_SAMPLERS: ReadonlySet<string> = new Set([
  'Euler a',
  'DPM2 a',
  'DPM++ SDE',
  'DPM++ 2M SDE',
  'DPM++ 2M SDE Heun',
  'DPM++ 3M SDE',
  'SA-Solver',
  'ER SDE',
  'RES Multistep SDE',
  'DDPM',
  'LCM',
  'TCD',
])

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

// GenerateParams' bounds in backend/better_diffusion_ui/models.py; test_frontend_contract.py checks they match
export const MIN_DIM = 256
export const MAX_DIM = 2048
export const MAX_STEPS = 150
export const MAX_CFG = 30
export const MAX_BATCH_SIZE = 16
export const MAX_BATCH_COUNT = 100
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

export type Orientation = 'portrait' | 'landscape'

export interface SizePreset {
  label: string
  w: number
  h: number
  ratio: number
}

const RATIO_SPECS = [
  [1, 1, 1024, 1024],
  [3, 4, 896, 1152],
  [2, 3, 832, 1216],
  [9, 16, 768, 1344],
] as const

export function sizePresetsForOrientation(orientation: Orientation): SizePreset[] {
  return RATIO_SPECS.map(([a, b, short, long]) =>
    orientation === 'landscape'
      ? { label: `${b}:${a}`, w: long, h: short, ratio: b / a }
      : { label: `${a}:${b}`, w: short, h: long, ratio: a / b },
  )
}

export const SIZE_PRESETS: readonly SizePreset[] = [
  ...sizePresetsForOrientation('portrait'),
  ...sizePresetsForOrientation('landscape').filter((p) => p.w !== p.h),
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

export function resolveAspectRatio(width: number, height: number, multiple = 8): number {
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) return 1
  const preset = SIZE_PRESETS.find((p) => matchesSizePreset(p, width, height, multiple))
  if (preset) return preset.ratio
  const swapped = SIZE_PRESETS.find((p) => matchesSizePreset(p, height, width, multiple))
  if (swapped) return 1 / swapped.ratio
  return width / height
}

// Names saved by older versions -> [sampler, schedule type]
const LEGACY_SAMPLER_NAMES: Record<string, [string, string | null]> = {
  EulerDiscreteScheduler: ['Euler', null],
  FlowMatchEulerDiscreteScheduler: ['Euler', null],
  'DPM++ 2M Karras': ['DPM++ 2M', 'Karras'],
}

export function matchHistorySampler(
  image: Pick<ImageMeta, 'sampler' | 'scheduler'>,
  arch: ArchitectureInfo | undefined,
): Pick<GenerateParams, 'sampler' | 'scheduler'> | null {
  const [sampler, scheduler] = LEGACY_SAMPLER_NAMES[image.sampler] ?? [
    image.sampler,
    image.scheduler ?? null,
  ]
  return arch?.samplers?.includes(sampler) ? { sampler, scheduler } : null
}

export function resolveSamplerForArch(
  sampler: string | null | undefined,
  arch: ArchitectureInfo | undefined,
  prediction?: string | null,
  variantId?: string | null,
): string | null {
  if (!arch) return sampler ?? null
  const samplers = availableSamplers(arch, prediction)
  if (samplers.length === 0) return null
  if (sampler && samplers.includes(sampler)) return sampler
  const defaultSampler = effectiveDefaultSampler(arch, variantId)
  return defaultSampler && samplers.includes(defaultSampler) ? defaultSampler : samplers[0]
}

export function resolveScheduleForArch(
  sampler: string | null,
  schedule: string | null | undefined,
  arch: ArchitectureInfo | undefined,
  prediction?: string | null,
): string | null {
  if (!arch) return schedule ?? null
  const schedules = availableSchedules(arch, sampler, prediction)
  return schedule && schedules.includes(schedule) ? schedule : (schedules[0] ?? null)
}

const RESET_SAMPLING_OPTIONS = Object.fromEntries(
  SAMPLING_OPTION_KEYS.map((k) => [k, null]),
) as Pick<GenerateParams, (typeof SAMPLING_OPTION_KEYS)[number]>

export const pickSamplingOptions = (m: Partial<SamplingOptions>) =>
  Object.fromEntries(SAMPLING_OPTION_KEYS.map((k) => [k, m[k] ?? null])) as Pick<
    GenerateParams,
    (typeof SAMPLING_OPTION_KEYS)[number]
  >

export function archDefaults(arch: ArchitectureInfo, p: GenerationSettings, variantId?: string | null) {
  const variant = activeVariantOf(arch, variantId)
  return {
    architecture: arch.id,
    variant: variant?.id ?? null,
    steps: variant?.default_steps ?? arch.default_steps,
    cfg: variant?.default_cfg ?? arch.default_cfg,
    sampler: effectiveDefaultSampler(arch, variantId),
    scheduler: null,
    ...RESET_SAMPLING_OPTIONS,
    a1111_prompt: p.a1111_prompt,
    cache: effectiveCaches(arch, variantId).find((c) => c.method === p.cache?.method) ?? null,
    width: clampDimension(p.width, arch.dimension_multiple),
    height: clampDimension(p.height, arch.dimension_multiple),
  }
}

export function isPrimaryModelSlot(slotKey: string): boolean {
  return slotKey === 'checkpoint' || slotKey === 'diffusion_model'
}

export function setModelComponent(
  params: GenerationSettings,
  slotKey: string,
  value: string,
): GenerationSettings {
  return {
    ...params,
    components: { ...params.components, [slotKey]: value },
    ...(isPrimaryModelSlot(slotKey) ? { prediction: null } : {}),
  }
}

export function cleanComponents(components: Record<string, string> | undefined): Record<string, string> {
  const out: Record<string, string> = {}
  for (const [k, v] of Object.entries(components ?? {})) {
    const trimmed = v.trim()
    if (trimmed) out[k] = trimmed
  }
  return out
}

function slotDefaultsForVariant(
  arch: Partial<Pick<ArchitectureInfo, 'id' | 'variants'>>,
  slot: ArchitectureInfo['slots'][number],
  variantId?: string | null,
): string[] {
  return activeVariantOf(arch, variantId)?.default_files?.[slot.key] ?? slot.default_files ?? []
}

function otherDefaultsForSlot(
  arch: Partial<Pick<ArchitectureInfo, 'id' | 'variants'>>,
  slot: ArchitectureInfo['slots'][number],
  variantId: string | null | undefined,
  architectures: ModelsCatalog['architectures'] | undefined,
): Set<string> {
  const ownDefaults = slotDefaultsForVariant(arch, slot, variantId)
  const own = new Set(ownDefaults)
  const others = new Set<string>()
  const activeVariant = activeVariantOf(arch, variantId)
  for (const v of arch.variants ?? []) {
    if (v.id === activeVariant?.id) continue
    for (const f of v.default_files?.[slot.key] ?? []) {
      if (!own.has(f)) others.add(f)
    }
  }
  for (const other of architectures ?? []) {
    if (other.id === arch.id) continue
    for (const s of other.slots) {
      if (s.folder !== slot.folder) continue
      for (const f of s.default_files ?? []) {
        if (!own.has(f)) others.add(f)
      }
    }
  }
  return others
}

function inheritedComponents(
  params: GenerationSettings,
  targetArch: ArchitectureInfo,
  prevArch: ArchitectureInfo | undefined,
): Record<string, string> {
  const out: Record<string, string> = {}
  if (!prevArch) return out
  for (const slot of targetArch.slots) {
    if (isPrimaryModelSlot(slot.key)) continue
    const prevSlot = prevArch.slots.find((s) => s.key === slot.key && s.folder === slot.folder)
    const value = prevSlot ? params.components?.[slot.key]?.trim() : undefined
    if (value) out[slot.key] = value
  }
  return out
}

export function resolveEffectiveComponents(
  params: Pick<GenerationSettings, 'architecture' | 'variant' | 'components'>,
  catalog: ModelsCatalog | undefined,
): Record<string, string> {
  const out: Record<string, string> = { ...params.components }
  const arch = catalog?.architectures.find((a) => a.id === params.architecture)
  if (catalog && arch) {
    for (const slot of arch.slots) {
      if (slot.required && !(slot.key in out)) {
        const ownDefaults = slotDefaultsForVariant(arch, slot, params.variant)
        const otherDefaults = otherDefaultsForSlot(arch, slot, params.variant, catalog.architectures)
        const picked = defaultComponentForSlot(slot, catalog.files, ownDefaults, otherDefaults)
        if (picked) out[slot.key] = picked
      }
    }
  }
  return out
}

export function switchArchitecture(
  params: GenerationSettings,
  targetArch: ArchitectureInfo,
  prevArch: ArchitectureInfo | undefined,
  catalog: ModelsCatalog | undefined,
  components?: Record<string, string>,
  variantId?: string | null,
): GenerationSettings {
  const targetVariantId = resolvedVariantId(targetArch, variantId)
  const nextComponents =
    components ??
    resolveEffectiveComponents(
      {
        architecture: targetArch.id,
        variant: targetVariantId,
        components: inheritedComponents(params, targetArch, prevArch),
      },
      catalog,
    )
  const loras = targetArch.lora_folder === prevArch?.lora_folder ? (params.loras ?? []) : []
  return { ...params, ...archDefaults(targetArch, params, targetVariantId), components: nextComponents, loras }
}

export function switchVariant(
  params: GenerationSettings,
  arch: ArchitectureInfo,
  variantId: string | null | undefined,
  catalog: ModelsCatalog | undefined,
  components?: Record<string, string>,
): GenerationSettings {
  const targetVariant = activeVariantOf(arch, variantId)
  const targetVariantId = targetVariant?.id ?? null
  const kept: Record<string, string> = {}
  for (const slot of arch.slots) {
    const value = params.components?.[slot.key]?.trim()
    if (!value) continue
    if (!isPrimaryModelSlot(slot.key) || !targetVariant?.default_files?.[slot.key]?.length) {
      kept[slot.key] = value
    }
  }
  const nextComponents =
    components ??
    resolveEffectiveComponents(
      { architecture: arch.id, variant: targetVariantId, components: kept },
      catalog,
    )
  return {
    ...params,
    ...archDefaults(arch, params, targetVariantId),
    components: nextComponents,
    loras: params.loras ?? [],
  }
}

function defaultComponentForSlot(
  slot: ArchitectureInfo['slots'][number],
  files: ModelsCatalog['files'] | undefined,
  ownDefaults?: readonly string[],
  otherDefaults?: ReadonlySet<string>,
): string | undefined {
  const localFiles = files?.[slot.folder] ?? []
  const defaults = ownDefaults ?? slot.default_files ?? []
  const localDefault = defaults.find((f) => localFiles.includes(f))
  if (isPrimaryModelSlot(slot.key)) {
    return localDefault ?? localFiles.find((f) => !otherDefaults?.has(f)) ?? defaults[0]
  }
  return localDefault ?? defaults[0] ?? localFiles[0]
}

export function removeDeletedModel(
  params: GenerationSettings,
  arch: Pick<ArchitectureInfo, 'slots' | 'lora_folder'> & Partial<Pick<ArchitectureInfo, 'id' | 'variants'>>,
  folder: string,
  name: string,
  files: ModelsCatalog['files'] | undefined,
  architectures?: ModelsCatalog['architectures'],
): GenerationSettings {
  let componentsChanged = false
  let primaryChanged = false
  const nextComponents = { ...params.components }
  for (const slot of arch.slots) {
    if (slot.folder !== folder) continue
    if (nextComponents[slot.key] === name) {
      delete nextComponents[slot.key]
      componentsChanged = true
      if (isPrimaryModelSlot(slot.key)) primaryChanged = true
    } else if (
      !(slot.key in nextComponents) &&
      isPrimaryModelSlot(slot.key) &&
      slot.required &&
      defaultComponentForSlot(
        slot,
        files,
        slotDefaultsForVariant(arch, slot, params.variant),
        arch.id && architectures ? otherDefaultsForSlot(arch, slot, params.variant, architectures) : undefined,
      ) === name
    ) {
      primaryChanged = true
    }
  }
  const nextLoras =
    arch.lora_folder === folder ? (params.loras ?? []).filter((l) => l.file !== name) : params.loras
  const lorasChanged = (nextLoras?.length ?? 0) !== (params.loras?.length ?? 0)
  const resetPrediction = primaryChanged && params.prediction != null
  if (!componentsChanged && !lorasChanged && !resetPrediction) return params
  return {
    ...params,
    ...(componentsChanged ? { components: nextComponents } : {}),
    ...(lorasChanged ? { loras: nextLoras } : {}),
    ...(resetPrediction ? { prediction: null } : {}),
  }
}

export function jobProgress(j: Job): number | null {
  if (j.stage === 'downloading' || j.stage === 'loading') {
    return j.progress != null ? Math.min(100, Math.max(0, j.progress * 100)) : null
  }
  if (j.stage === 'generating') {
    const total = j.total_steps ?? j.params.steps
    return j.step > 0 && total > 0 ? Math.min(100, Math.max(0, (j.step / total) * 100)) : null
  }
  return null
}

export function formatStageDuration(seconds: number): string {
  const s = Math.max(0, seconds)
  if (s < 60) return `${s.toFixed(1)}s`
  const mins = Math.floor(s / 60)
  const rem = Math.floor(s % 60)
  return `${mins}m ${String(rem).padStart(2, '0')}s`
}

export function countChangedOptions(
  keys: readonly (keyof SamplingOptions)[],
  params: GenerationSettings,
  defaults: SamplingOptions,
): number {
  return keys.filter(
    (k) =>
      params[k] != null &&
      defaults[k] != null &&
      JSON.stringify(params[k]) !== JSON.stringify(defaults[k]),
  ).length
}
