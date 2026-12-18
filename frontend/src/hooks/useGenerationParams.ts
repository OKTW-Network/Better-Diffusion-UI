import { useMemo, useState } from 'react'
import type { ArchitectureInfo, GenerateParams, ModelEntry, ModelsCatalog } from '@/api/client'
import type { InspectedParams } from '@/components/ParamsInspectorPanel'
import {
  archDefaults,
  clampDimension,
  defaultComponentForSlot,
  matchHistorySampler,
  MAX_CFG,
  MAX_STEPS,
  pickSamplingOptions,
  removeDeletedModel,
  resolveAspectRatio,
  resolveSamplerForArch,
  resolveScheduleForArch,
  setModelComponent,
  type GenerationSettings,
} from '@/lib/generation'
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
    const effectiveComponents: Record<string, string> = { ...genParams.components }
    if (catalog && activeArch) {
      for (const slot of activeArch.slots) {
        if (slot.required && !(slot.key in effectiveComponents)) {
          const picked = defaultComponentForSlot(slot, catalog.files)
          if (picked) effectiveComponents[slot.key] = picked
        }
      }
    }
    const effectiveSampler = resolveSamplerForArch(genParams.sampler, activeArch, genParams.prediction)
    return {
      ...genParams,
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
    setGenParams((p) => {
      const nextComponents: Record<string, string> = {}
      for (const slot of arch.slots) {
        if (slot.required) {
          const picked = defaultComponentForSlot(slot, catalog?.files)
          if (picked) nextComponents[slot.key] = picked
        }
      }
      const loras = arch.lora_folder === activeArch?.lora_folder ? p.loras : []
      return { ...p, ...archDefaults(arch, p), components: nextComponents, loras }
    })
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
      if (p.architecture !== m.architecture) {
        return { ...p, ...archDefaults(targetArch, p), components: { ...m.components }, loras: m.loras ?? [] }
      }
      const sampler = resolveSamplerForArch(p.sampler, targetArch, null)
      return {
        ...p,
        architecture: m.architecture,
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
    const sampling = matchHistorySampler(m, targetArch)
    setGenParams((p) => ({
      ...p,
      architecture: m.architecture,
      components: { ...m.components },
      loras: m.loras ?? [],
      width: m.width,
      height: m.height,
      steps: m.steps,
      cfg: m.cfg,
      sampler: sampling?.sampler ?? resolveSamplerForArch(null, targetArch),
      scheduler: sampling?.scheduler ?? null,
      ...pickSamplingOptions(m),
      seed: m.seed,
    }))
    setPrompt(m.prompt)
    setNegativePrompt(m.negative_prompt)
    relockRatio(m.width, m.height, targetArch)
    if (m.negative_prompt.trim()) setShowNegative(true)
  }

  /** Add a library model: a LoRA, or a component whose default prompt fills an empty prompt. */
  function applyLibraryModel(e: ModelEntry, arch: ArchitectureInfo) {
    if (arch.id !== genParams.architecture) changeArchitecture(arch)
    if (arch.lora_folder === e.folder) {
      const lora = { file: e.name, weight: e.meta.preferred_weight ?? 1 }
      setGenParams((p) => ({ ...p, loras: [...(p.loras ?? []).filter((l) => l.file !== e.name), lora] }))
      return
    }
    const slot = arch.slots.find((s) => s.folder === e.folder)
    if (slot) setComponent(slot.key, e.name)
    const defaultPrompt = (e.meta.default_prompt || e.meta.trigger_words?.join(', ') || '').trim()
    if (defaultPrompt) setPrompt((cur) => (cur.trim() ? cur : defaultPrompt))
  }

  function forgetModel(e: ModelEntry) {
    setGenParams((p) => {
      const arch = archById(p.architecture)
      return arch ? removeDeletedModel(p, arch, e.folder, e.name, catalog?.files) : p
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
    const components: Record<string, string> = {}
    for (const [k, v] of Object.entries(effectiveGenParams.components ?? {})) {
      if (v.trim()) components[k] = v.trim()
    }
    const mult = activeArch?.dimension_multiple ?? 8
    const sanitized: GenerationSettings = {
      ...effectiveGenParams,
      components,
      width: clampDimension(genParams.width, mult),
      height: clampDimension(genParams.height, mult),
      steps: Math.round(clampNumber(genParams.steps, 1, MAX_STEPS, 1)),
      cfg: clampNumber(genParams.cfg, 0, MAX_CFG, 0),
      seed: genParams.seed == null ? null : String(genParams.seed),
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
    applyFields,
    applyModel,
    applySize,
    applyAll,
    applyLibraryModel,
    forgetModel,
    insertIntoPrompt,
    commitForSubmit,
  }
}
