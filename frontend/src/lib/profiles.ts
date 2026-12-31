import { hashKey } from '@tanstack/react-query'
import type { Locale } from '../locales/en.ts'
import {
  SAMPLING_OPTION_KEYS,
  type ArchitectureInfo,
  type CacheOptions,
  type ImageMeta,
  type ModelEntry,
  type ModelsCatalog,
  type Profile,
  type ProfileGeneration,
  type ProfileSystem,
  type SamplingOptions,
  type SystemSettings,
} from '../api/client.ts'
import {
  activeVariantOf,
  availableSamplers,
  availableSchedules,
  clampDimension,
  cleanComponents,
  effectiveCaches,
  effectiveDefaults,
  isPrimaryModelSlot,
  isValidVariantForArch,
  matchHistorySampler,
  resolveAspectRatio,
  resolvedVariantId,
  resolveEffectiveComponents,
  resolveSamplerForArch,
  resolveScheduleForArch,
  switchArchitecture,
  switchVariant,
  type GenerationSettings,
} from './generation.ts'
import { stripSafetensorsExt } from './utils.ts'

export type ProfileGroupId = 'model' | 'lora' | 'prompt' | 'dimensions' | 'sampling' | 'cache' | 'batch' | 'system'

export type ProfileFieldKey =
  | 'base_model'
  | 'clip_skip'
  | 'prediction'
  | 'loras'
  | 'prompt'
  | 'negative_prompt'
  | 'a1111_prompt'
  | 'dimensions'
  | 'sampler'
  | 'steps'
  | 'cfg'
  | 'seed'
  | 'cfg_rescale'
  | 'shift'
  | 'skip_layers'
  | 'cache'
  | 'batch_size'
  | 'batch_count'
  | 'batch_seed_mode'
  | 'cpu_offload'
  | 'vae_tiling'
  | 'compute_dtype'
  | 'vae_dtype'
  | 'torch_compile'
  | 'quant_matmul'
  | 'int8_attention'
  | 'lora_fuse'
  | 'tunable_op'
  | 'fast_safetensors'
  | 'cpu_rng'
  | 'device_index'

interface ProfileFieldSpec {
  key: ProfileFieldKey
  group: ProfileGroupId
  labelKey: keyof Locale
  section: 'generation' | 'system'
  jsonKeys: readonly string[]
  archOption?: keyof SamplingOptions
}

interface ProfileGroupSpec {
  id: ProfileGroupId
  labelKey: keyof Locale
  fields:readonly ProfileFieldSpec[]
}

const SKIP_LAYER_KEYS = [
  'skip_layers',
  'slg_layers',
  'slg_scale',
  'skip_layer_start',
  'skip_layer_stop',
] as const

const gen = (
  key: ProfileFieldKey,
  group: ProfileGroupId,
  labelKey: keyof Locale,
  jsonKeys: readonly string[],
  archOption?: keyof SamplingOptions,
): ProfileFieldSpec => ({ key, group, labelKey, section: 'generation', jsonKeys, archOption })

const sys = (
  key: ProfileFieldKey,
  labelKey: keyof Locale,
  jsonKeys: readonly string[],
): ProfileFieldSpec => ({ key, group: 'system', labelKey, section: 'system', jsonKeys })

export const PROFILE_GROUPS: readonly ProfileGroupSpec[] = [
  {
    id: 'model',
    labelKey: 'model',
    fields: [
      gen('base_model', 'model', 'profileFieldBaseModel', ['architecture', 'variant', 'components']),
      gen('clip_skip', 'model', 'clipSkip', ['clip_skip'], 'clip_skip'),
      gen('prediction', 'model', 'predictionType', ['prediction'], 'prediction'),
    ],
  },
  {
    id: 'lora',
    labelKey: 'profileGroupLora',
    fields: [gen('loras', 'lora', 'profileGroupLora', ['loras'])],
  },
  {
    id: 'prompt',
    labelKey: 'prompt',
    fields: [
      gen('prompt', 'prompt', 'prompt', ['prompt']),
      gen('negative_prompt', 'prompt', 'negativePrompt', ['negative_prompt']),
      gen('a1111_prompt', 'prompt', 'a1111Prompt', ['a1111_prompt'], 'a1111_prompt'),
    ],
  },
  {
    id: 'dimensions',
    labelKey: 'dimensions',
    fields: [gen('dimensions', 'dimensions', 'dimensions', ['width', 'height'])],
  },
  {
    id: 'sampling',
    labelKey: 'sampling',
    fields: [
      gen('sampler', 'sampling', 'sampler', ['sampler', 'scheduler']),
      gen('steps', 'sampling', 'steps', ['steps']),
      gen('cfg', 'sampling', 'cfgScale', ['cfg']),
      gen('seed', 'sampling', 'seed', ['seed']),
      gen('cfg_rescale', 'sampling', 'cfgRescale', ['cfg_rescale'], 'cfg_rescale'),
      gen('shift', 'sampling', 'shift', ['shift'], 'shift'),
      gen('skip_layers', 'sampling', 'skipLayers', SKIP_LAYER_KEYS, 'skip_layers'),
    ],
  },
  {
    id: 'cache',
    labelKey: 'cache',
    fields: [gen('cache', 'cache', 'cache', ['cache'])],
  },
  {
    id: 'batch',
    labelKey: 'batch',
    fields: [
      gen('batch_size', 'batch', 'batchSize', ['batch_size']),
      gen('batch_count', 'batch', 'batchCount', ['batch_count']),
      gen('batch_seed_mode', 'batch', 'batchSeedMode', ['batch_seed_mode']),
    ],
  },
  {
    id: 'system',
    labelKey: 'profileGroupSystem',
    fields: [
      sys('cpu_offload', 'cpuOffload', ['cpu_offload']),
      sys('vae_tiling', 'vaeTiling', ['vae_tiling', 'vae_tile_size']),
      sys('compute_dtype', 'computePrecision', ['compute_dtype']),
      sys('vae_dtype', 'vaePrecision', ['vae_dtype']),
      sys('torch_compile', 'profileFieldTorchCompile', ['torch_compile']),
      sys('quant_matmul', 'quantMatmul', ['quant_matmul']),
      sys('int8_attention', 'int8Attention', ['int8_attention']),
      sys('lora_fuse', 'fuseLora', ['lora_fuse']),
      sys('tunable_op', 'profileFieldTunableOp', ['tunable_op']),
      sys('fast_safetensors', 'fastLoading', ['fast_safetensors']),
      sys('cpu_rng', 'cpuRandom', ['cpu_rng']),
      sys('device_index', 'profileFieldGpu', ['device_index']),
    ],
  },
] as const

const ALL_PROFILE_FIELDS: readonly ProfileFieldSpec[] = PROFILE_GROUPS.flatMap((g) => g.fields)

export const FIELD_SPEC_BY_KEY = Object.fromEntries(
  ALL_PROFILE_FIELDS.map((f) => [f.key, f]),
) as Record<ProfileFieldKey, ProfileFieldSpec>

export const GROUP_SPEC_BY_ID = Object.fromEntries(
  PROFILE_GROUPS.map((g) => [g.id, g]),
) as Record<ProfileGroupId, ProfileGroupSpec>

const archSupportsOption = (
  arch: ArchitectureInfo | undefined,
  opt: keyof SamplingOptions,
  variantId?: string | null,
): boolean => effectiveDefaults(arch, variantId)[opt] != null

/** Deep equality of JSON values, ignoring key order. */
export const sameValue = (a: unknown, b: unknown): boolean => hashKey([a]) === hashKey([b])

export function readProfileField(
  field: ProfileFieldKey,
  generation: ProfileGeneration | Record<string, unknown>,
  system: ProfileSystem | Record<string, unknown>,
): unknown {
  const spec = FIELD_SPEC_BY_KEY[field]
  const bag = (spec.section === 'generation' ? generation : system) as Record<string, unknown>
  if (spec.jsonKeys.length === 1) {
    const val = bag[spec.jsonKeys[0]]
    return val === undefined ? null : val
  }
  return Object.fromEntries(spec.jsonKeys.map((k) => [k, bag[k]]))
}

export function savedFieldsOf(profile: Pick<Profile, 'generation' | 'system'>): Set<ProfileFieldKey> {
  const saved = new Set<ProfileFieldKey>()
  for (const field of ALL_PROFILE_FIELDS) {
    const bag = field.section === 'generation' ? profile.generation : profile.system
    if (field.jsonKeys.some((k) => Object.hasOwn(bag, k))) saved.add(field.key)
  }
  return saved
}

/** False for hand-written profiles naming model files but no architecture: the draft then only borrows the workspace's. */
export function draftArchIsKnown(
  profile: Pick<Profile, 'generation' | 'system'>,
  included: ReadonlySet<ProfileFieldKey>,
  modelEdited: boolean,
): boolean {
  if (!included.has('base_model')) return false
  return modelEdited || profile.generation.architecture != null || !savedFieldsOf(profile).has('base_model')
}

export function savedGroupsOf(profile: Pick<Profile, 'generation' | 'system'>): ProfileGroupId[] {
  const saved = savedFieldsOf(profile)
  return PROFILE_GROUPS.filter((g) => g.fields.some((f) => saved.has(f.key))).map((g) => g.id)
}

export function availableFieldsForArch(
  arch: ArchitectureInfo | undefined,
  profile?: Pick<Profile, 'generation' | 'system'>,
  variantId?: string | null,
): Set<ProfileFieldKey> {
  const saved = profile ? savedFieldsOf(profile) : null
  const out = new Set<ProfileFieldKey>()
  for (const field of ALL_PROFILE_FIELDS) {
    if (!field.archOption || archSupportsOption(arch, field.archOption, variantId) || saved?.has(field.key)) {
      out.add(field.key)
    }
  }
  return out
}

export type CheckState = 'checked' | 'unchecked' | 'indeterminate'

export function groupCheckState(
  groupId: ProfileGroupId,
  selected: ReadonlySet<ProfileFieldKey>,
  available: ReadonlySet<ProfileFieldKey>,
): CheckState {
  const fields = GROUP_SPEC_BY_ID[groupId].fields.filter((f) => available.has(f.key))
  if (fields.length === 0) return 'unchecked'
  const count = fields.filter((f) => selected.has(f.key)).length
  if (count === 0) return 'unchecked'
  return count === fields.length ? 'checked' : 'indeterminate'
}

export function toggleGroupSelection(
  groupId: ProfileGroupId,
  selected: ReadonlySet<ProfileFieldKey>,
  available: ReadonlySet<ProfileFieldKey>,
): Set<ProfileFieldKey> {
  const next = new Set(selected)
  const fields = GROUP_SPEC_BY_ID[groupId].fields.filter((f) => available.has(f.key))
  const state = groupCheckState(groupId, selected, available)
  for (const f of fields) {
    if (state === 'checked') next.delete(f.key)
    else next.add(f.key)
  }
  return next
}

function buildNormalizedGenRecord(
  genParams: GenerationSettings,
  prompt: string,
  negativePrompt: string,
  arch: ArchitectureInfo | undefined,
  components: Record<string, string>,
  filterByArch = true,
): Record<string, unknown> {
  const defaults = effectiveDefaults(arch, genParams.variant)
  const sampler =
    !filterByArch && genParams.sampler !== undefined
      ? genParams.sampler
      : resolveSamplerForArch(genParams.sampler, arch, genParams.prediction, genParams.variant)
  const scheduler =
    !filterByArch && genParams.scheduler !== undefined
      ? genParams.scheduler
      : resolveScheduleForArch(sampler, genParams.scheduler, arch, genParams.prediction)
  const record: Record<string, unknown> = {
    architecture: genParams.architecture,
    variant: !filterByArch ? (genParams.variant ?? null) : resolvedVariantId(arch, genParams.variant),
    components,
    loras: (genParams.loras ?? []).map((l) => ({ file: l.file, weight: l.weight ?? 1 })),
    prompt,
    negative_prompt: negativePrompt,
    width: genParams.width,
    height: genParams.height,
    steps: genParams.steps,
    cfg: genParams.cfg,
    sampler,
    scheduler,
    seed: genParams.seed ?? null,
    batch_size: genParams.batch_size ?? 1,
    batch_count: genParams.batch_count ?? 1,
    batch_seed_mode: genParams.batch_seed_mode ?? 'increment',
    cache: genParams.cache ?? null,
  }
  for (const k of SAMPLING_OPTION_KEYS) {
    if (filterByArch) {
      record[k] = archSupportsOption(arch, k, genParams.variant) ? (genParams[k] ?? defaults[k] ?? null) : null
    } else {
      record[k] = genParams[k] ?? (archSupportsOption(arch, k, genParams.variant) ? defaults[k] : null) ?? null
    }
  }
  return record
}

export function captureProfilePayload(
  selected: ReadonlySet<ProfileFieldKey>,
  currentGen: GenerationSettings,
  prompt: string,
  negativePrompt: string,
  currentSystem: SystemSettings,
  activeArch: ArchitectureInfo | undefined,
  options?: {
    filterByArch?: boolean
    preserveOmittedFrom?: Pick<Profile, 'generation' | 'system'>
    editedKeys?: ReadonlySet<string>
  },
): { generation: ProfileGeneration; system: ProfileSystem } {
  const filterByArch = options?.filterByArch ?? true
  const orig = options?.preserveOmittedFrom
  const origSaved = orig ? savedFieldsOf(orig) : null
  const sourceGen = buildNormalizedGenRecord(
    currentGen,
    prompt,
    negativePrompt,
    activeArch,
    cleanComponents(currentGen.components),
    filterByArch,
  )
  const sourceSys = currentSystem as unknown as Record<string, unknown>
  const generation: Record<string, unknown> = {}
  const system: Record<string, unknown> = {}

  for (const key of selected) {
    const spec = FIELD_SPEC_BY_KEY[key]
    if (filterByArch && spec.archOption && !archSupportsOption(activeArch, spec.archOption, currentGen.variant)) continue
    const src = spec.section === 'generation' ? sourceGen : sourceSys
    const dst = spec.section === 'generation' ? generation : system
    const origBag = orig?.[spec.section] ?? null
    const preserveOmitted = origBag !== null && (origSaved?.has(key) ?? false)
    for (const k of spec.jsonKeys) {
      if (preserveOmitted && !Object.hasOwn(origBag, k) && !options?.editedKeys?.has(k)) continue
      const val = src[k]
      if ((spec.archOption || k === 'variant') && val == null) continue
      dst[k] = val === undefined ? null : structuredClone(val)
    }
  }

  return {
    generation: generation as ProfileGeneration,
    system: system as ProfileSystem,
  }
}

export function mergeProfileDraft(
  profile: Pick<Profile, 'generation' | 'system'>,
  workspaceGen: GenerationSettings,
  workspaceSys: SystemSettings,
  catalog: ModelsCatalog | undefined,
): { gen: GenerationSettings; sys: SystemSettings } {
  const hasArch = profile.generation.architecture != null
  let base: GenerationSettings = workspaceGen
  if (hasArch) {
    const targetArch = catalog?.architectures.find((a) => a.id === profile.generation.architecture)
    const curArch = catalog?.architectures.find((a) => a.id === workspaceGen.architecture)
    if (targetArch && targetArch.id !== workspaceGen.architecture) {
      base = switchArchitecture(workspaceGen, targetArch, curArch, undefined, {}, profile.generation.variant)
    } else if (targetArch) {
      const targetVariant = resolvedVariantId(targetArch, profile.generation.variant)
      const curVariant = resolvedVariantId(targetArch, workspaceGen.variant)
      base =
        targetVariant !== curVariant
          ? switchVariant(workspaceGen, targetArch, targetVariant, undefined, {})
          : { ...workspaceGen, variant: targetVariant, components: {}, prediction: null }
    }
  }
  const nextGen: Record<string, unknown> = { ...base }
  for (const [k, v] of Object.entries(profile.generation)) {
    if (k === 'prompt' || k === 'negative_prompt' || v === undefined) continue
    nextGen[k] = structuredClone(v)
  }
  const merged = nextGen as unknown as GenerationSettings
  const arch = catalog?.architectures.find((a) => a.id === merged.architecture)
  const sampler =
    hasArch || !Object.hasOwn(profile.generation, 'sampler')
      ? resolveSamplerForArch(merged.sampler, arch, merged.prediction, merged.variant)
      : merged.sampler
  const scheduler =
    hasArch || !Object.hasOwn(profile.generation, 'scheduler')
      ? resolveScheduleForArch(sampler ?? null, merged.scheduler, arch, merged.prediction)
      : merged.scheduler
  return {
    gen: {
      ...merged,
      sampler,
      scheduler,
    },
    sys: applyProfileToSystem(workspaceSys, profile, savedFieldsOf(profile)) ?? workspaceSys,
  }
}

interface GenerationWorkspaceState {
  genParams: GenerationSettings
  prompt: string
  negativePrompt: string
  lockedRatio: number | null
  showNegative: boolean
}

/** The architecture a profile's model goes to, or undefined when its files fit no slot there. */
function baseModelTarget(
  { architecture, variant, components }: ProfileGeneration,
  currentArchitecture: string,
  catalog: ModelsCatalog | undefined,
): ArchitectureInfo | undefined {
  const arch = catalog?.architectures.find((a) => a.id === (architecture || currentArchitecture))
  if (!arch || !isValidVariantForArch(arch, variant)) return undefined
  if (architecture) return arch
  const keys = Object.keys(cleanComponents(components ?? {}))
  return keys.length === 0 || arch.slots.some((s) => keys.includes(s.key)) ? arch : undefined
}

export function applyProfileToGeneration(
  current: GenerationWorkspaceState,
  profile: Pick<Profile, 'generation'>,
  selected: ReadonlySet<ProfileFieldKey>,
  catalog: ModelsCatalog | undefined,
): GenerationWorkspaceState {
  const g = profile.generation
  const archById = (id: string) => catalog?.architectures.find((a) => a.id === id)
  const curArch = archById(current.genParams.architecture)
  let next: GenerationSettings = { ...current.genParams }
  let nextPrompt = current.prompt
  let nextNegativePrompt = current.negativePrompt
  let nextLockedRatio = current.lockedRatio
  let nextShowNegative = current.showNegative

  // 1. Model & architecture switch
  if (selected.has('base_model') && (g.architecture || g.variant || g.components)) {
    const targetArch = baseModelTarget(g, current.genParams.architecture, catalog)
    if (targetArch) {
      const nextComponents = g.components ? cleanComponents(g.components) : undefined
      if (targetArch.id !== current.genParams.architecture) {
        next = switchArchitecture(next, targetArch, curArch, undefined, nextComponents ?? {}, g.variant)
      } else {
        const curVariant = resolvedVariantId(targetArch, current.genParams.variant)
        const targetVariant =
          g.architecture || g.variant !== undefined
            ? resolvedVariantId(targetArch, g.variant)
            : curVariant
        if (targetVariant !== curVariant) {
          next = switchVariant(next, targetArch, targetVariant, undefined, nextComponents)
        } else if (nextComponents !== undefined) {
          const curEff = resolveEffectiveComponents(current.genParams, catalog)
          const nextEff = resolveEffectiveComponents(
            { architecture: targetArch.id, variant: next.variant, components: nextComponents },
            catalog,
          )
          const primaryChanged = targetArch.slots.some(
            (s) =>
              isPrimaryModelSlot(s.key) &&
              (curEff[s.key]?.trim() || '') !== (nextEff[s.key]?.trim() || ''),
          )
          next = {
            ...next,
            architecture: targetArch.id,
            components: nextComponents,
            ...(primaryChanged ? { prediction: null } : {}),
          }
        }
      }
    }
  }

  const finalArch = archById(next.architecture)
  const dimMult = finalArch?.dimension_multiple ?? 8

  // 2. LoRAs (replace entire list, including clearing with [])
  if (selected.has('loras') && Array.isArray(g.loras)) {
    next = { ...next, loras: g.loras.map((l) => ({ file: l.file, weight: l.weight ?? 1 })) }
  }

  // 3. Dimensions (apply whichever of width/height are present)
  if (selected.has('dimensions')) {
    let sizeChanged = false
    if (typeof g.width === 'number') {
      next = { ...next, width: clampDimension(g.width, dimMult) }
      sizeChanged = true
    }
    if (typeof g.height === 'number') {
      next = { ...next, height: clampDimension(g.height, dimMult) }
      sizeChanged = true
    }
    if (sizeChanged && nextLockedRatio !== null && next.width > 0 && next.height > 0) {
      nextLockedRatio = resolveAspectRatio(next.width, next.height, dimMult)
    }
  }

  // 4. Core sampling scalars
  if (selected.has('steps') && typeof g.steps === 'number') {
    next = { ...next, steps: g.steps }
  }
  if (selected.has('cfg') && typeof g.cfg === 'number') {
    next = { ...next, cfg: g.cfg }
  }
  if (selected.has('seed') && Object.hasOwn(g, 'seed')) {
    next = { ...next, seed: g.seed ?? null }
  }
  if (selected.has('batch_size') && typeof g.batch_size === 'number') {
    next = { ...next, batch_size: g.batch_size }
  }
  if (selected.has('batch_count') && typeof g.batch_count === 'number') {
    next = { ...next, batch_count: g.batch_count }
  }
  if (selected.has('batch_seed_mode') && g.batch_seed_mode != null) {
    next = { ...next, batch_seed_mode: g.batch_seed_mode }
  }
  if (selected.has('cache') && Object.hasOwn(g, 'cache')) {
    // the defaults fill in parameters a hand-written profile leaves out
    const defaults = effectiveCaches(finalArch, next.variant).find((c) => c.method === g.cache?.method)
    next = { ...next, cache: defaults ? ({ ...defaults, ...g.cache } as CacheOptions) : null }
  }

  // 5. Architecture-conditional options (table-driven)
  const finalDefaults = effectiveDefaults(finalArch, next.variant)
  const optionPatch: Record<string, unknown> = {}
  for (const spec of ALL_PROFILE_FIELDS) {
    if (!spec.archOption || !selected.has(spec.key) || !archSupportsOption(finalArch, spec.archOption, next.variant)) {
      continue
    }
    for (const k of spec.jsonKeys) {
      if (Object.hasOwn(g, k)) {
        optionPatch[k] = structuredClone((g as Record<string, unknown>)[k] ?? null)
      }
    }
  }
  if (Object.keys(optionPatch).length > 0) {
    next = { ...next, ...optionPatch }
    if (archSupportsOption(finalArch, 'skip_layers', next.variant)) {
      const start = next.skip_layer_start ?? finalDefaults.skip_layer_start ?? 0
      const stop = next.skip_layer_stop ?? finalDefaults.skip_layer_stop ?? 1
      if (start > stop) {
        if ('skip_layer_start' in optionPatch && !('skip_layer_stop' in optionPatch)) {
          next = { ...next, skip_layer_stop: start }
        } else if ('skip_layer_stop' in optionPatch && !('skip_layer_start' in optionPatch)) {
          next = { ...next, skip_layer_start: stop }
        }
      }
    }
  }

  // 6. Sampler & scheduler applied only when supported by the final architecture and prediction
  const applySampler = selected.has('sampler') && Object.hasOwn(g, 'sampler')
  const applyScheduler = selected.has('sampler') && Object.hasOwn(g, 'scheduler')
  const supportedSamplers = finalArch ? availableSamplers(finalArch, next.prediction) : null
  const samplerAccepted =
    !applySampler || g.sampler == null || !supportedSamplers || supportedSamplers.includes(g.sampler)
  if (applySampler && samplerAccepted) {
    next = { ...next, sampler: g.sampler ?? null, scheduler: null }
  }
  if (finalArch && next.sampler != null && supportedSamplers && !supportedSamplers.includes(next.sampler)) {
    next = { ...next, sampler: resolveSamplerForArch(next.sampler, finalArch, next.prediction, next.variant) }
  }
  const effSampler = resolveSamplerForArch(next.sampler, finalArch, next.prediction, next.variant)
  const supportedSchedules = finalArch ? availableSchedules(finalArch, effSampler, next.prediction) : null
  if (applyScheduler && samplerAccepted) {
    if (g.scheduler == null) {
      next = { ...next, scheduler: null }
    } else if (!supportedSchedules || supportedSchedules.includes(g.scheduler)) {
      next = { ...next, scheduler: g.scheduler }
    }
  }
  if (finalArch && next.scheduler != null && supportedSchedules && !supportedSchedules.includes(next.scheduler)) {
    next = { ...next, scheduler: null }
  }

  // 7. Prompts
  if (selected.has('prompt') && typeof g.prompt === 'string') {
    nextPrompt = g.prompt
  }
  if (selected.has('negative_prompt') && typeof g.negative_prompt === 'string') {
    nextNegativePrompt = g.negative_prompt
    if (nextNegativePrompt.trim()) nextShowNegative = true
  }

  return {
    genParams: next,
    prompt: nextPrompt,
    negativePrompt: nextNegativePrompt,
    lockedRatio: nextLockedRatio,
    showNegative: nextShowNegative,
  }
}

/** A library model as a profile: a LoRA, or a component whose default prompt fills an empty prompt. */
export function libraryModelProfile(
  entry: ModelEntry,
  arch: ArchitectureInfo,
  genParams: GenerationSettings,
  prompt: string,
  catalog: ModelsCatalog | undefined,
  variantId?: string | null,
): Pick<Profile, 'name' | 'generation' | 'system'> {
  const curArch = catalog?.architectures.find((a) => a.id === genParams.architecture)
  const switching = arch.id !== genParams.architecture
  const requestedVariant = variantId ?? (switching ? undefined : genParams.variant)
  const targetVariant = activeVariantOf(arch, requestedVariant)
  const switchingVariant =
    !switching && targetVariant !== undefined && targetVariant.id !== resolvedVariantId(arch, genParams.variant)
  let base = genParams
  if (switching) base = switchArchitecture(genParams, arch, curArch, catalog, undefined, targetVariant?.id)
  else if (switchingVariant) base = switchVariant(genParams, arch, targetVariant.id, catalog)
  const generation: ProfileGeneration = {}
  if (arch.lora_folder === entry.folder) {
    if (switching) {
      Object.assign(generation, {
        architecture: arch.id,
        ...(targetVariant ? { variant: targetVariant.id } : {}),
        components: base.components,
      })
    }
    generation.loras = [
      ...(base.loras ?? []).filter((l) => l.file !== entry.name),
      { file: entry.name, weight: entry.meta.preferred_weight ?? 1 },
    ]
  } else {
    const slot = arch.slots.find((s) => s.folder === entry.folder)
    generation.architecture = arch.id
    if (targetVariant) generation.variant = targetVariant.id
    generation.components = { ...base.components, ...(slot ? { [slot.key]: entry.name } : {}) }
    const defaultPrompt = (entry.meta.default_prompt || entry.meta.trigger_words?.join(', ') || '').trim()
    if (defaultPrompt && !prompt.trim()) generation.prompt = defaultPrompt
  }
  return { name: stripSafetensorsExt(entry.name), generation, system: {} }
}

/** An image's generation parameters as a profile (excluding batch and system settings). */
export function imageParamsProfile(
  image: Pick<
    ImageMeta,
    | 'architecture'
    | 'variant'
    | 'components'
    | 'loras'
    | 'prompt'
    | 'negative_prompt'
    | 'width'
    | 'height'
    | 'steps'
    | 'cfg'
    | 'seed'
    | 'sampler'
    | 'scheduler'
    | 'cache'
    | (typeof SAMPLING_OPTION_KEYS)[number]
  >,
  catalog: ModelsCatalog | undefined,
): Pick<Profile, 'name' | 'generation' | 'system'> {
  const targetArch = catalog?.architectures.find((a) => a.id === image.architecture)
  let targetVariant: string | null | undefined
  if (targetArch) {
    if (targetArch.variants?.length) targetVariant = resolvedVariantId(targetArch, image.variant)
  } else if (image.variant != null) {
    targetVariant = image.variant
  }
  const matchedSampler = image.sampler ? matchHistorySampler(image, targetArch) : null
  const generation: ProfileGeneration = {
    architecture: image.architecture,
    ...(targetVariant != null ? { variant: targetVariant } : {}),
    components: cleanComponents(image.components),
    loras: (image.loras ?? []).map((l) => ({ file: l.file, weight: l.weight ?? 1 })),
    prompt: image.prompt,
    negative_prompt: image.negative_prompt,
    width: image.width,
    height: image.height,
    steps: image.steps,
    cfg: image.cfg,
    seed: image.seed || null,
    cache: image.cache ?? null,
    ...(matchedSampler ?? (image.sampler ? { sampler: image.sampler, scheduler: image.scheduler ?? null } : {})),
  }
  for (const k of SAMPLING_OPTION_KEYS) {
    if (archSupportsOption(targetArch, k, targetVariant) || image[k] != null) {
      ;(generation as Record<string, unknown>)[k] = image[k] ?? null
    }
  }
  return { name: '', generation, system: {} }
}

export function applyProfileToSystem(
  currentSystem: SystemSettings,
  profile: Pick<Profile, 'system'>,
  selected: ReadonlySet<ProfileFieldKey>,
): SystemSettings | null {
  const s = profile.system
  const patch: Record<string, unknown> = {}
  for (const field of selected) {
    const spec = FIELD_SPEC_BY_KEY[field]
    if (spec.section !== 'system') continue
    for (const k of spec.jsonKeys) {
      if (!Object.hasOwn(s, k)) continue
      const nextVal = s[k as keyof ProfileSystem]
      const curVal = currentSystem[k as keyof SystemSettings] ?? null
      if (!Object.is(nextVal ?? null, curVal)) patch[k] = nextVal
    }
  }
  return Object.keys(patch).length === 0 ? null : ({ ...currentSystem, ...patch } as SystemSettings)
}

export interface ProfileDiffEntry {
  category: ProfileGroupId
  field: ProfileFieldKey
  before: unknown
  after: unknown
  /** `reset`: not taken from the profile, but changed as a side effect of applying it */
  reason: 'profile' | 'reset'
  missingFiles?: string[]
}

/** The sampler field also holds the scheduler, which can be unsupported on its own. */
type UnsupportedField = ProfileFieldKey | 'scheduler'

interface ProfileDiff {
  entries: ProfileDiffEntry[]
  unchangedCount: number
  unsupportedFields: UnsupportedField[]
  nextSystem: SystemSettings | null
  beforeGenParams: GenerationSettings
  afterGenParams: GenerationSettings
}

export function missingFilesForField(
  field: 'base_model' | 'loras',
  architecture: string | undefined,
  components: Record<string, string> | undefined,
  loras: ReadonlyArray<{ file: string }> | undefined,
  catalog: ModelsCatalog | undefined,
): string[] {
  if (!catalog) return []
  const arch = catalog.architectures.find((a) => a.id === architecture)
  const archs = arch ? [arch] : catalog.architectures
  const missing: string[] = []
  if (field === 'base_model') {
    for (const [slotKey, file] of Object.entries(components ?? {})) {
      if (!file.trim()) continue
      const slots = archs.flatMap((a) => a.slots.filter((s) => s.key === slotKey))
      const found = slots.some(
        (s) => catalog.files[s.folder]?.includes(file) || s.default_files?.includes(file),
      )
      if (slots.length > 0 && !found) missing.push(file)
    }
  } else {
    const local = new Set(archs.flatMap((a) => catalog.files[a.lora_folder] ?? []))
    for (const lora of loras ?? []) {
      if (!local.has(lora.file)) missing.push(lora.file)
    }
  }
  return missing
}

function unsupportedPartOf(
  spec: ProfileFieldSpec,
  { sampler, scheduler, cache }: ProfileGeneration,
  arch: ArchitectureInfo | undefined,
  applied: GenerationSettings,
): UnsupportedField | null {
  if (!arch) return null
  if (spec.archOption) return archSupportsOption(arch, spec.archOption, applied.variant) ? null : spec.key
  if (spec.key === 'cache') {
    return cache && !effectiveCaches(arch, applied.variant).some((c) => c.method === cache.method) ? 'cache' : null
  }
  if (spec.key !== 'sampler') return null
  if (sampler != null && !availableSamplers(arch, applied.prediction).includes(sampler)) return 'sampler'
  const activeSampler = resolveSamplerForArch(applied.sampler, arch, applied.prediction, applied.variant)
  if (scheduler != null && !availableSchedules(arch, activeSampler, applied.prediction).includes(scheduler)) {
    return 'scheduler'
  }
  return null
}

export function computeProfileDiff(
  current: {
    genParams: GenerationSettings
    prompt: string
    negativePrompt: string
    system: SystemSettings
  },
  profile: Pick<Profile, 'generation' | 'system'>,
  selected: ReadonlySet<ProfileFieldKey>,
  catalog: ModelsCatalog | undefined,
): ProfileDiff {
  const afterGen = applyProfileToGeneration(
    {
      genParams: current.genParams,
      prompt: current.prompt,
      negativePrompt: current.negativePrompt,
      lockedRatio: null,
      showNegative: false,
    },
    profile,
    selected,
    catalog,
  )
  const nextSystem = applyProfileToSystem(current.system, profile, selected)
  const afterSys = nextSystem ?? current.system
  const saved = savedFieldsOf(profile)

  const beforeArch = catalog?.architectures.find((a) => a.id === current.genParams.architecture)
  const afterArch = catalog?.architectures.find((a) => a.id === afterGen.genParams.architecture)
  const beforeComponents = cleanComponents(resolveEffectiveComponents(current.genParams, catalog))
  const afterComponents = cleanComponents(resolveEffectiveComponents(afterGen.genParams, catalog))
  const beforeGenRec = buildNormalizedGenRecord(
    current.genParams,
    current.prompt,
    current.negativePrompt,
    beforeArch,
    beforeComponents,
  )
  const afterGenRec = buildNormalizedGenRecord(
    afterGen.genParams,
    afterGen.prompt,
    afterGen.negativePrompt,
    afterArch,
    afterComponents,
  )

  const entries: ProfileDiffEntry[] = []
  let unchangedCount = 0
  const unsupportedFields: UnsupportedField[] = []

  for (const spec of ALL_PROFILE_FIELDS) {
    const beforeVal = readProfileField(spec.key, beforeGenRec, current.system)
    const afterVal = readProfileField(spec.key, afterGenRec, afterSys)
    const requested = selected.has(spec.key) && saved.has(spec.key)
    let unsupported: UnsupportedField | null = null
    if (requested && spec.key === 'base_model') {
      if (catalog && !baseModelTarget(profile.generation, current.genParams.architecture, catalog)) {
        unsupported = 'base_model'
      }
    } else if (requested) {
      unsupported = unsupportedPartOf(spec, profile.generation, afterArch, afterGen.genParams)
    }
    if (unsupported) unsupportedFields.push(unsupported)
    const samplerStillApplied = unsupported === 'scheduler' && Object.hasOwn(profile.generation, 'sampler')
    const fromProfile = requested && (unsupported === null || samplerStillApplied)

    if (sameValue(beforeVal, afterVal)) {
      if (fromProfile) unchangedCount += 1
      continue
    }

    let missingFiles: string[] | undefined
    if (spec.key === 'base_model' || spec.key === 'loras') {
      const m = missingFilesForField(
        spec.key,
        afterGen.genParams.architecture,
        spec.key === 'base_model' ? afterComponents : undefined,
        spec.key === 'loras' ? afterGen.genParams.loras : undefined,
        catalog,
      )
      if (m.length > 0) missingFiles = m
    }

    entries.push({
      category: spec.group,
      field: spec.key,
      before: beforeVal,
      after: afterVal,
      reason: fromProfile ? 'profile' : 'reset',
      ...(missingFiles ? { missingFiles } : {}),
    })
  }

  return {
    entries,
    unchangedCount,
    unsupportedFields,
    nextSystem,
    beforeGenParams: { ...current.genParams, components: beforeComponents },
    afterGenParams: { ...afterGen.genParams, components: afterComponents },
  }
}
