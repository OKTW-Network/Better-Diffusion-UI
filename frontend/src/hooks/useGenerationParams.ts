import { useMemo, useState } from 'react'
import type { ArchitectureInfo, GenerateParams, ModelEntry, ModelsCatalog, Profile } from '@/api/client'
import type { InspectedParams } from '@/components/ParamsInspectorPanel'
import {
  archDefaults,
  clampDimension,
  cleanComponents,
  matchHistorySampler,
  MAX_BATCH_COUNT,
  MAX_BATCH_SIZE,
  MAX_CFG,
  MAX_STEPS,
  pickSamplingOptions,
  removeDeletedModel,
  resolveAspectRatio,
  resolvedVariantId,
  resolveEffectiveComponents,
  resolveSamplerForArch,
  resolveScheduleForArch,
  setModelComponent,
  switchArchitecture,
  switchVariant,
  type GenerationSettings,
} from '@/lib/generation'
import { applyProfileToGeneration, type ProfileFieldKey } from '@/lib/profiles'
import type { SessionState } from '@/lib/sessionState'

const clampNumber = (n: number, min: number, max: number, fallback: number) =>
  Math.min(max, Math.max(min, Number.isFinite(n) ? n : fallback))

/** The prompts and generation settings being edited, and the ways the UI changes them. */
export function useGenerationParams(
  initial: Pick<SessionState, 'params' | 'lockedRatio' | 'showNegative'>,
  catalog: ModelsCatalog | undefined,
) {
  const [prompt, setPrompt] = useState(initial.params.prompt)
  const [negativePrompt, setNegativePrompt] = useState(initial.params.negative_prompt)
  const [genParams, setGenParams] = useState<GenerationSettings>(() => {
    const { prompt: _p, negative_prompt: _n, ...rest } = initial.params
    return rest
  })
  const [lockedRatio, setLockedRatio] = useState<number | null>(initial.lockedRatio)
  const [showNegative, setShowNegative] = useState(initial.showNegative)

  const archById = (id: string) => catalog?.architectures.find((a) => a.id === id)
  const activeArch = archById(genParams.architecture)

  const effectiveGenParams: GenerationSettings = useMemo(() => {
    const effectiveVariant = activeArch
      ? resolvedVariantId(activeArch, genParams.variant)
      : (genParams.variant ?? null)
    const effectiveComponents = resolveEffectiveComponents(
      { ...genParams, variant: effectiveVariant },
      catalog,
    )
    const effectiveSampler = resolveSamplerForArch(
      genParams.sampler,
      activeArch,
      genParams.prediction,
      effectiveVariant,
    )
    return {
      ...genParams,
      variant: effectiveVariant,
      components: effectiveComponents,
      sampler: effectiveSampler,
      scheduler: resolveScheduleForArch(effectiveSampler, genParams.scheduler, activeArch, genParams.prediction),
    }
  }, [genParams, catalog, activeArch])

  const set = <K extends keyof GenerationSettings>(k: K, v: GenerationSettings[K]) =>
    setGenParams((p) => ({ ...p, [k]: v }))

  const setSize = (width: number, height: number) => setGenParams((p) => ({ ...p, width, height }))

  const setComponent = (slotKey: string, value: string) =>
    setGenParams((p) => setModelComponent(p, slotKey, value))

  const relockRatio = (width: number, height: number, arch: ArchitectureInfo | undefined) =>
    setLockedRatio((r) =>
      r !== null && width > 0 && height > 0 ? resolveAspectRatio(width, height, arch?.dimension_multiple ?? 8) : r,
    )

  function changeArchitecture(arch: ArchitectureInfo) {
    setGenParams((p) => switchArchitecture(p, arch, activeArch, catalog))
  }

  function changeVariant(variantId: string) {
    if (!activeArch) return
    setGenParams((p) => switchVariant(p, activeArch, variantId, catalog))
  }

  function applyFields(patch: Partial<GenerateParams>) {
    const { prompt: nextPrompt, negative_prompt: nextNegative, ...rest } = patch
    if (nextPrompt !== undefined) setPrompt(nextPrompt)
    if (nextNegative !== undefined) {
      setNegativePrompt(nextNegative)
      if (nextNegative.trim()) setShowNegative(true)
    }
    if (Object.keys(rest).length > 0) setGenParams((p) => ({ ...p, ...rest }))
  }

  function applyModel(m: InspectedParams) {
    const targetArch = archById(m.architecture)
    if (!targetArch) return false
    setGenParams((p) => {
      const variant = resolvedVariantId(targetArch, m.variant)
      const curVariant = resolvedVariantId(targetArch, p.variant)
      if (p.architecture !== m.architecture || variant !== curVariant) {
        return {
          ...p,
          ...archDefaults(targetArch, p, variant),
          components: { ...m.components },
          loras: m.loras ?? [],
        }
      }
      const sampler = resolveSamplerForArch(p.sampler, targetArch, null, variant)
      return {
        ...p,
        architecture: m.architecture,
        variant,
        components: { ...m.components },
        loras: m.loras ?? [],
        prediction: null,
        sampler,
        scheduler: resolveScheduleForArch(sampler, p.scheduler, targetArch, null),
      }
    })
    return true
  }

  function applySize(width: number, height: number) {
    setSize(width, height)
    relockRatio(width, height, activeArch)
  }

  function applyAll(m: InspectedParams) {
    const targetArch = archById(m.architecture)
    const variant = targetArch ? resolvedVariantId(targetArch, m.variant) : (m.variant ?? null)
    const sampling = matchHistorySampler(m, targetArch)
    setGenParams((p) => ({
      ...p,
      architecture: m.architecture,
      variant,
      components: { ...m.components },
      loras: m.loras ?? [],
      width: m.width,
      height: m.height,
      steps: m.steps,
      cfg: m.cfg,
      sampler: sampling?.sampler ?? resolveSamplerForArch(null, targetArch, undefined, variant),
      scheduler: sampling?.scheduler ?? null,
      ...pickSamplingOptions(m),
      cache: m.cache ?? null,
      seed: m.seed,
    }))
    setPrompt(m.prompt)
    setNegativePrompt(m.negative_prompt)
    relockRatio(m.width, m.height, targetArch)
    if (m.negative_prompt.trim()) setShowNegative(true)
  }

  function applyProfile(profile: Pick<Profile, 'generation'>, selected: ReadonlySet<ProfileFieldKey>) {
    const next = applyProfileToGeneration(
      { genParams, prompt, negativePrompt, lockedRatio, showNegative },
      profile,
      selected,
      catalog,
    )
    setGenParams(next.genParams)
    setPrompt(next.prompt)
    setNegativePrompt(next.negativePrompt)
    setLockedRatio(next.lockedRatio)
    setShowNegative(next.showNegative)
  }

  function forgetModel(e: ModelEntry) {
    setGenParams((p) => {
      const arch = archById(p.architecture)
      return arch ? removeDeletedModel(p, arch, e.folder, e.name, catalog?.files, catalog?.architectures) : p
    })
  }

  function insertIntoPrompt(text: string) {
    setPrompt((cur) => {
      const base = cur.replace(/[\s,]+$/, '')
      return base ? `${base}, ${text}` : text
    })
  }

  /** Clamp the settings into the backend's limits, keep the result as the edited state, and return it. */
  function commitForSubmit(tidiedPrompt: string, tidiedNegative: string): GenerateParams {
    const components = cleanComponents(effectiveGenParams.components)
    const mult = activeArch?.dimension_multiple ?? 8
    const sanitized: GenerationSettings = {
      ...effectiveGenParams,
      components,
      width: clampDimension(genParams.width, mult),
      height: clampDimension(genParams.height, mult),
      steps: Math.round(clampNumber(genParams.steps, 1, MAX_STEPS, 1)),
      cfg: clampNumber(genParams.cfg, 0, MAX_CFG, 0),
      seed: genParams.seed == null ? null : String(genParams.seed),
      batch_size: Math.round(clampNumber(genParams.batch_size ?? 1, 1, MAX_BATCH_SIZE, 1)),
      batch_count: Math.round(clampNumber(genParams.batch_count ?? 1, 1, MAX_BATCH_COUNT, 1)),
      batch_seed_mode: genParams.batch_seed_mode ?? 'increment',
    }
    setGenParams({ ...sanitized, scheduler: genParams.scheduler })
    setPrompt(tidiedPrompt)
    setNegativePrompt(tidiedNegative)
    return { ...sanitized, prompt: tidiedPrompt, negative_prompt: tidiedNegative }
  }

  return {
    prompt,
    setPrompt,
    negativePrompt,
    setNegativePrompt,
    genParams,
    effectiveGenParams,
    activeArch,
    lockedRatio,
    setLockedRatio,
    showNegative,
    setShowNegative,
    set,
    setSize,
    setComponent,
    changeArchitecture,
    changeVariant,
    applyFields,
    applyModel,
    applySize,
    applyAll,
    applyProfile,
    forgetModel,
    insertIntoPrompt,
    commitForSubmit,
  }
}
