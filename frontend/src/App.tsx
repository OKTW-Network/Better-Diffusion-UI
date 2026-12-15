import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Check, Loader2 } from 'lucide-react'
import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react'
import { useTranslation } from 'react-i18next'
import {
  FINAL,
  cancelJob,
  createJob,
  deleteImage,
  getHealth,
  getImages,
  getJob,
  getModels,
  getSettings,
  jobEventsUrl,
  SAMPLING_OPTION_KEYS,
  updateSettings,
  type ArchitectureInfo,
  type GenerateParams,
  type ImageMeta,
  type Job,
  type ModelEntry,
  type ModelsCatalog,
  type SystemSettings,
} from '@/api/client'
import { GenerationStage } from '@/components/GenerationStage'
import { HistoryInspectorPanel } from '@/components/HistoryInspectorPanel'
const ModelLibrary = lazy(() =>
  import('@/components/ModelLibrary').then((m) => ({ default: m.ModelLibrary })),
)
import { NavSidebar, type NavSection } from '@/components/NavSidebar'
import { SettingsSidebar } from '@/components/SettingsSidebar'
import { entryKey, useDownloads, useIdentifyAll } from '@/components/useModelLibrary'
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from '@/components/ui/alert-dialog'
import { Sheet, SheetContent } from '@/components/ui/sheet'
import i18n, { phaseText } from '@/i18n'
import { tidyPrompt, type PromptAssistSettings } from '@/lib/promptAssist'
import { loadSessionState, saveSessionState } from '@/lib/sessionState'
import {
  availableSamplers,
  availableSchedules,
  clampDimension,
  ignoresNegativePrompt,
  resolveAspectRatio,
} from '@/lib/utils'
import type { GenerationSettings, PromptMode, SettingsTab } from '@/types'

const EMPTY_IMAGES: ImageMeta[] = []
const DESKTOP_QUERY = '(min-width: 768px) and (min-height: 500px)'
const MOBILE_SHEET_CLASS =
  'gap-0 bg-background pt-[env(safe-area-inset-top)] pb-[env(safe-area-inset-bottom)] overscroll-contain desktop:hidden'

function subscribeDesktop(onStoreChange: () => void) {
  const mq = window.matchMedia(DESKTOP_QUERY)
  mq.addEventListener('change', onStoreChange)
  return () => mq.removeEventListener('change', onStoreChange)
}

const getDesktopSnapshot = () => window.matchMedia(DESKTOP_QUERY).matches

function useIsDesktop() {
  return useSyncExternalStore(subscribeDesktop, getDesktopSnapshot, () => true)
}

// Names saved by older versions -> [sampler, schedule type]
const LEGACY_SAMPLER_NAMES: Record<string, [string, string | null]> = {
  EulerDiscreteScheduler: ['Euler', null],
  FlowMatchEulerDiscreteScheduler: ['Euler', null],
  'DPM++ 2M Karras': ['DPM++ 2M', 'Karras'],
}

function matchHistorySampler(
  image: ImageMeta,
  arch: ArchitectureInfo | undefined,
): Pick<GenerateParams, 'sampler' | 'scheduler'> | null {
  const [sampler, scheduler] = LEGACY_SAMPLER_NAMES[image.sampler] ?? [
    image.sampler,
    image.scheduler ?? null,
  ]
  return arch?.samplers?.includes(sampler) ? { sampler, scheduler } : null
}

function resolveSamplerForArch(
  sampler: string | null | undefined,
  arch: ArchitectureInfo | undefined,
  prediction?: string | null,
): string | null {
  if (!arch) return sampler ?? null
  const samplers = availableSamplers(arch, prediction)
  if (samplers.length === 0) return null
  if (sampler && samplers.includes(sampler)) return sampler
  return arch.default_sampler && samplers.includes(arch.default_sampler)
    ? arch.default_sampler
    : samplers[0]
}

function resolveSchedulerForArch(
  sampler: string | null,
  scheduler: string | null | undefined,
  arch: ArchitectureInfo | undefined,
  prediction?: string | null,
): string | null {
  if (!arch) return scheduler ?? null
  const schedules = availableSchedules(arch, sampler, prediction)
  return scheduler && schedules.includes(scheduler) ? scheduler : (schedules[0] ?? null)
}

const RESET_SAMPLING_OPTIONS = Object.fromEntries(
  SAMPLING_OPTION_KEYS.map((k) => [k, null]),
) as Pick<GenerateParams, (typeof SAMPLING_OPTION_KEYS)[number]>

const pickSamplingOptions = (m: ImageMeta) =>
  Object.fromEntries(SAMPLING_OPTION_KEYS.map((k) => [k, m[k] ?? null])) as Pick<
    GenerateParams,
    (typeof SAMPLING_OPTION_KEYS)[number]
  >

function archDefaults(arch: ArchitectureInfo, p: GenerationSettings) {
  return {
    architecture: arch.id,
    steps: arch.default_steps,
    cfg: arch.default_cfg,
    sampler: arch.default_sampler ?? null,
    scheduler: null,
    ...RESET_SAMPLING_OPTIONS,
    width: clampDimension(p.width, arch.dimension_multiple),
    height: clampDimension(p.height, arch.dimension_multiple),
  }
}

function defaultComponentForSlot(
  slot: ArchitectureInfo['slots'][number],
  files: ModelsCatalog['files'] | undefined,
): string | undefined {
  const localFiles = files?.[slot.folder] ?? []
  const defaults = slot.default_files ?? []
  const localDefault = defaults.find((f) => localFiles.includes(f))
  if (slot.key === 'checkpoint' || slot.key === 'diffusion_model') {
    return localDefault ?? localFiles[0] ?? defaults[0]
  }
  return localDefault ?? defaults[0] ?? localFiles[0]
}

type MobilePanel = 'none' | 'menu' | 'settings' | 'inspector'

const FIELD_LABELS = {
  prompt: 'prompt',
  negative_prompt: 'negativePrompt',
  model: 'model',
  size: 'size',
  sampler: 'sampler',
  options: 'samplingOptions',
  steps: 'steps',
  cfg: 'cfgScale',
  seed: 'seed',
} as const

export default function App() {
  const { t } = useTranslation()
  const qc = useQueryClient()
  const health = useQuery({
    queryKey: ['health'],
    queryFn: getHealth,
    refetchInterval: 5000,
    staleTime: 4000,
    retry: false,
  })
  const settingsQuery = useQuery({ queryKey: ['settings'], queryFn: getSettings })
  const models = useQuery({ queryKey: ['models'], queryFn: getModels })
  const images = useQuery({ queryKey: ['images'], queryFn: getImages })
  const downloads = useDownloads()
  const identifyAll = useIdentifyAll()
  const { refetch: refetchModels } = models

  useEffect(() => {
    if (health.isSuccess) void qc.refetchQueries({ predicate: (q) => q.state.status === 'error' })
  }, [health.isSuccess, qc])
  useEffect(() => {
    if (health.error?.message.startsWith('401')) location.reload()
  }, [health.error])

  const isDesktop = useIsDesktop()
  const [initialSession] = useState(loadSessionState)
  const [prompt, setPrompt] = useState(initialSession.params.prompt)
  const [negativePrompt, setNegativePrompt] = useState(initialSession.params.negative_prompt)
  const [genParams, setGenParams] = useState<GenerationSettings>(() => {
    const { prompt: _p, negative_prompt: _n, ...rest } = initialSession.params
    return rest
  })
  const [job, setJob] = useState<Job | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const [cancellingId, setCancellingId] = useState<string | null>(null)
  const [submitError, setSubmitError] = useState<string | null>(null)
  const [activeImage, setActiveImage] = useState<ImageMeta | null>(null)
  const [selectedHistoryId, setSelectedHistoryId] = useState<string | null>(null)
  const [pendingDeleteId, setPendingDeleteId] = useState<string | null>(null)
  const [pendingArchSwitch, setPendingArchSwitch] = useState<{
    entry: ModelEntry
    targetArch: ArchitectureInfo
  } | null>(null)
  const [lockedRatio, setLockedRatio] = useState<number | null>(initialSession.lockedRatio)
  const [promptMode, setPromptMode] = useState<PromptMode>(initialSession.promptMode)
  const [showNegative, setShowNegative] = useState(initialSession.showNegative)
  const [recentlyApplied, setRecentlyApplied] = useState<string | null>(null)
  const [recentlyAppliedModel, setRecentlyAppliedModel] = useState<string | null>(null)
  const [darkMode, setDarkMode] = useState(() =>
    document.documentElement.classList.contains('dark'),
  )
  const [settingsTab, setSettingsTab] = useState<SettingsTab>(initialSession.settingsTab)
  const [mobilePanel, setMobilePanel] = useState<MobilePanel>('none')
  const [navSection, setNavSection] = useState<NavSection | null>('history')
  const [inspectorOpen, setInspectorOpen] = useState(true)
  const [mobileToast, setMobileToast] = useState<string | null>(null)
  const [restoringJobId, setRestoringJobId] = useState(initialSession.jobId)

  const submittingRef = useRef(false)
  const feedbackTimerRef = useRef<number | null>(null)
  const toastTimerRef = useRef<number | null>(null)

  const settingsMutation = useMutation({
    mutationFn: updateSettings,
    onSuccess: (saved) => qc.setQueryData(['settings'], saved),
  })
  const deleteImageMutation = useMutation({
    mutationFn: deleteImage,
    onSuccess: (_, id) => {
      const currentList = qc.getQueryData<ImageMeta[]>(['images']) ?? EMPTY_IMAGES
      const idx = currentList.findIndex((m) => m.id === id)
      const nextList = currentList.filter((m) => m.id !== id)
      qc.setQueryData(['images'], nextList)
      setActiveImage((cur) => (cur?.id === id ? null : cur))
      setSelectedHistoryId((cur) => {
        if (cur !== id) return cur
        const fallback = nextList[idx] ?? nextList[idx - 1]
        return fallback ? fallback.id : null
      })
      if (nextList.length === 0) {
        setMobilePanel((p) => (p === 'inspector' ? 'none' : p))
      }
    },
    onError: (err) => {
      setSubmitError(String(err))
      void qc.invalidateQueries({ queryKey: ['images'] })
    },
    onSettled: () => setPendingDeleteId(null),
  })
  const { mutate: saveSettings } = settingsMutation
  const { mutate: runDeleteImage } = deleteImageMutation
  const handleDeleteImage = (id: string) => setPendingDeleteId(id)
  const systemSettings: SystemSettings =
    settingsMutation.isPending && settingsMutation.variables
      ? settingsMutation.variables
      : (settingsQuery.data ?? {
          compute_dtype: 'auto',
          vae_dtype: 'auto',
          cpu_offload: 'off',
          vae_tiling: true,
          vae_tile_size: 512,
          torch_compile: false,
          quant_matmul: false,
          lora_fuse: false,
          tunable_op: false,
          fast_safetensors: true,
          cpu_rng: true,
        })

  const activeJobId = job && !FINAL.includes(job.status) ? job.id : restoringJobId
  useEffect(() => {
    saveSessionState({
      params: { ...genParams, prompt, negative_prompt: negativePrompt },
      lockedRatio,
      promptMode,
      showNegative,
      settingsTab,
      darkMode,
      jobId: activeJobId,
    })
  }, [genParams, prompt, negativePrompt, lockedRatio, promptMode, showNegative, settingsTab, darkMode, activeJobId])

  // Resume tracking a job that was running before a reload (e.g. tab discarded while sleeping)
  useEffect(() => {
    const id = initialSession.jobId
    if (!id) return
    let stopped = false
    let retryTimer: number | undefined
    const load = async () => {
      try {
        const j = await getJob(id)
        if (stopped) return
        if (j) setJob((cur) => cur ?? j)
        setRestoringJobId(undefined)
      } catch {
        if (!stopped) retryTimer = window.setTimeout(() => void load(), 3000)
      }
    }
    void load()
    return () => {
      stopped = true
      window.clearTimeout(retryTimer)
    }
  }, [initialSession])

  useEffect(() => {
    return () => {
      if (feedbackTimerRef.current !== null) {
        window.clearTimeout(feedbackTimerRef.current)
      }
      if (toastTimerRef.current !== null) {
        window.clearTimeout(toastTimerRef.current)
      }
    }
  }, [])

  const activeArch = models.data?.architectures.find((a) => a.id === genParams.architecture)
  const effectiveGenParams: GenerationSettings = useMemo(() => {
    const effectiveComponents: Record<string, string> = { ...genParams.components }
    if (models.data && activeArch) {
      for (const slot of activeArch.slots) {
        if (slot.required && !(slot.key in effectiveComponents)) {
          const picked = defaultComponentForSlot(slot, models.data.files)
          if (picked) effectiveComponents[slot.key] = picked
        }
      }
    }
    const effectiveSampler = resolveSamplerForArch(genParams.sampler, activeArch, genParams.prediction)
    return {
      ...genParams,
      components: effectiveComponents,
      sampler: effectiveSampler,
      scheduler: resolveSchedulerForArch(effectiveSampler, genParams.scheduler, activeArch, genParams.prediction),
    }
  }, [genParams, models.data, activeArch])

  const set = <K extends keyof GenerationSettings>(k: K, v: GenerationSettings[K]) =>
    setGenParams((p) => ({ ...p, [k]: v }))

  const imageList = images.data ?? EMPTY_IMAGES
  const selectedHistory = selectedHistoryId
    ? (imageList.find((m) => m.id === selectedHistoryId) ?? null)
    : null

  const busy = job !== null && !FINAL.includes(job.status)
  const totalSteps = job ? (job.total_steps ?? job.params.steps) : 0
  const progressRatio = job?.progress ?? (job && totalSteps > 0 ? job.step / totalSteps : 0)
  const progress = Math.min(100, Math.max(0, progressRatio * 100))
  let statusText: string | null = null
  let statusDetail: string | null = null
  const cancelling = busy && cancellingId === job.id
  const phase = busy ? phaseText(job) : null
  if (busy) {
    if (job.status === 'queued') {
      statusText = t('queued')
    } else if (phase) {
      statusText = phase[0]
      statusDetail = phase[1]
    } else if (job.step === 0) {
      statusText = t('loadingModel')
    } else {
      statusText = t('generating')
      statusDetail = `${job.step} / ${totalSteps}`
      const rate = job.step_rate
      if (rate) {
        const speed = rate >= 1 ? `${rate.toFixed(2)} it/s` : `${(1 / rate).toFixed(2)} s/it`
        statusDetail += ` · ${speed}`
        if (totalSteps > job.step) statusDetail += ` · ${t('secondsLeft', { n: Math.ceil((totalSteps - job.step) / rate) })}`
      }
    }
  }

  // Track the current job over SSE; refetch the gallery when it finishes
  useEffect(() => {
    if (!job?.id) return
    const id = job.id
    let es: EventSource | null = null
    let retryTimer: number | undefined
    let stopped = false

    const update = (j: Job) => {
      // SSE messages omit `preview` when it is unchanged; keep the one already shown
      setJob((cur) => (cur?.id === j.id ? { ...cur, ...j } : j))
      if (!FINAL.includes(j.status)) return
      stopped = true
      es?.close()
      if (j.status === 'done') {
        if (j.image) setActiveImage(j.image)
        qc.invalidateQueries({ queryKey: ['images'] })
        qc.invalidateQueries({ queryKey: ['models'] })
      }
    }

    const recover = async () => {
      try {
        const j = await getJob(id)
        if (stopped) return
        if (j === null) {
          stopped = true
          setJob((cur) => cur && { ...cur, status: 'error', error: i18n.t('lostConnection') })
          return
        }
        update(j)
        if (!stopped) connect()
      } catch {
        if (!stopped) retryTimer = window.setTimeout(() => void recover(), 3000)
      }
    }

    const connect = () => {
      const source = new EventSource(jobEventsUrl(id))
      es = source
      source.addEventListener('message', (e) => update(JSON.parse(e.data)))
      source.addEventListener('error', () => {
        if (source.readyState === EventSource.CLOSED && !stopped) void recover()
      })
    }

    connect()
    return () => {
      stopped = true
      es?.close()
      window.clearTimeout(retryTimer)
    }
  }, [job?.id, qc])

  // Reset open mobile drawer when entering desktop layout
  if (isDesktop && mobilePanel !== 'none') setMobilePanel('none')

  const navigateHistory = useCallback(
    (delta: -1 | 1) => {
      const idx = imageList.findIndex((m) => m.id === selectedHistoryId)
      const next = imageList[idx + delta]
      if (idx >= 0 && next) setSelectedHistoryId(next.id)
    },
    [imageList, selectedHistoryId],
  )

  // Keyboard shortcuts while inspecting history
  useEffect(() => {
    if (!selectedHistory || pendingDeleteId !== null || pendingArchSwitch !== null || mobilePanel !== 'none') return
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.defaultPrevented) return
      const target = e.target as HTMLElement | null
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.isContentEditable)
      ) {
        return
      }
      if (e.key === 'Escape') {
        setSelectedHistoryId(null)
      } else if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
        e.preventDefault()
        navigateHistory(e.key === 'ArrowLeft' ? -1 : 1)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [selectedHistory, pendingDeleteId, pendingArchSwitch, mobilePanel, navigateHistory])

  function showMobileToast(message: string) {
    if (toastTimerRef.current !== null) {
      window.clearTimeout(toastTimerRef.current)
    }
    setMobileToast(message)
    toastTimerRef.current = window.setTimeout(() => {
      setMobileToast(null)
      toastTimerRef.current = null
    }, 2000)
  }

  function triggerFeedback(key: string, options?: { modelKey?: string; toastField?: string }) {
    if (key !== 'prompt' && key !== 'negative_prompt') {
      setSettingsTab('generation')
    }
    if (feedbackTimerRef.current !== null) {
      window.clearTimeout(feedbackTimerRef.current)
    }
    setRecentlyApplied(key)
    setRecentlyAppliedModel(options?.modelKey ?? null)
    feedbackTimerRef.current = window.setTimeout(() => {
      setRecentlyApplied(null)
      setRecentlyAppliedModel(null)
      feedbackTimerRef.current = null
    }, 1200)
    if ((mobilePanel === 'inspector' || mobilePanel === 'menu') && key !== 'all') {
      const label = FIELD_LABELS[key as keyof typeof FIELD_LABELS]
      const field = options?.toastField ?? (label ? t(label) : key)
      showMobileToast(t('appliedField', { field }))
    }
  }

  function handleArchitectureChange(arch: ArchitectureInfo) {
    const files = models.data?.files
    setGenParams((p) => {
      const nextComponents: Record<string, string> = {}
      for (const slot of arch.slots) {
        if (slot.required) {
          const picked = defaultComponentForSlot(slot, files)
          if (picked) nextComponents[slot.key] = picked
        }
      }
      const loras = arch.lora_folder === activeArch?.lora_folder ? p.loras : []
      return { ...p, ...archDefaults(arch, p), components: nextComponents, loras }
    })
  }

  function handleComponentChange(slotKey: string, value: string) {
    setGenParams((p) => ({
      ...p,
      components: { ...p.components, [slotKey]: value },
    }))
  }

  function applyFields(patch: Partial<GenerateParams>, feedbackKey: string) {
    const { prompt: nextPrompt, negative_prompt: nextNegative, ...rest } = patch
    if (nextPrompt !== undefined) setPrompt(nextPrompt)
    if (nextNegative !== undefined) {
      setNegativePrompt(nextNegative)
      if (nextNegative.trim()) setShowNegative(true)
    }
    if (Object.keys(rest).length > 0) {
      setGenParams((p) => ({ ...p, ...rest }))
    }
    triggerFeedback(feedbackKey)
  }

  function applyModel(m: ImageMeta) {
    const targetArch = models.data?.architectures.find((a) => a.id === m.architecture)
    if (!targetArch) return
    setGenParams((p) => {
      if (p.architecture !== m.architecture) {
        return { ...p, ...archDefaults(targetArch, p), components: { ...m.components }, loras: m.loras ?? [] }
      }
      const sampler = resolveSamplerForArch(p.sampler, targetArch, p.prediction)
      return {
        ...p,
        architecture: m.architecture,
        components: { ...m.components },
        loras: m.loras ?? [],
        sampler,
        scheduler: resolveSchedulerForArch(sampler, p.scheduler, targetArch, p.prediction),
      }
    })
    triggerFeedback('model')
  }

  function applySize(width: number, height: number) {
    setGenParams((p) => ({ ...p, width, height }))
    setLockedRatio((r) =>
      r !== null && width > 0 && height > 0
        ? resolveAspectRatio(width, height, activeArch?.dimension_multiple ?? 8)
        : r,
    )
    triggerFeedback('size')
  }

  function applyAll(m: ImageMeta) {
    const targetArch = models.data?.architectures.find((a) => a.id === m.architecture)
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
    setLockedRatio((r) =>
      r !== null && m.width > 0 && m.height > 0
        ? resolveAspectRatio(m.width, m.height, targetArch?.dimension_multiple ?? 8)
        : r,
    )
    if (m.negative_prompt.trim()) {
      setShowNegative(true)
    }
    triggerFeedback('all')
    if (mobilePanel === 'inspector') {
      setMobilePanel('none')
      setSelectedHistoryId(null)
      showMobileToast(t('allApplied'))
    }
  }

  async function generate(assistSettings: PromptAssistSettings) {
    if (busy || submittingRef.current) return
    const tidiedPrompt = tidyPrompt(prompt, assistSettings)
    const tidiedNegative = tidyPrompt(negativePrompt, assistSettings)
    if (!tidiedPrompt.trim()) {
      if (promptMode === 'collapsed') setPromptMode('default')
      setSubmitError(t('enterPromptFirst'))
      return
    }
    const missingSlot = activeArch?.slots.find(
      (s) => s.required && !(effectiveGenParams.components?.[s.key] ?? '').trim(),
    )
    if (missingSlot) {
      setSubmitError(t('selectSlotFirst', { slot: missingSlot.label }))
      return
    }

    const cleanedComponents: Record<string, string> = {}
    for (const [k, v] of Object.entries(effectiveGenParams.components ?? {})) {
      if (v.trim()) cleanedComponents[k] = v.trim()
    }

    setSubmitError(null)
    setSelectedHistoryId(null)
    const mult = activeArch?.dimension_multiple ?? 8
    const sanitizedGen: GenerationSettings = {
      ...effectiveGenParams,
      components: cleanedComponents,
      width: clampDimension(genParams.width, mult),
      height: clampDimension(genParams.height, mult),
      steps: Math.round(Math.min(150, Math.max(1, Number.isFinite(genParams.steps) ? genParams.steps : 1))),
      cfg: Math.min(30, Math.max(0, Number.isFinite(genParams.cfg) ? genParams.cfg : 0)),
      seed: genParams.seed == null ? null : String(genParams.seed),
    }
    setGenParams(sanitizedGen)
    setPrompt(tidiedPrompt)
    setNegativePrompt(tidiedNegative)
    const sanitized: GenerateParams = {
      ...sanitizedGen,
      prompt: tidiedPrompt,
      negative_prompt: tidiedNegative,
    }
    submittingRef.current = true
    setSubmitting(true)
    try {
      setJob(await createJob(sanitized))
    } catch (e) {
      setSubmitError(String(e))
    }
    submittingRef.current = false
    setSubmitting(false)
  }

  function toggleDarkMode() {
    setDarkMode((prev) => {
      const next = !prev
      document.documentElement.classList.toggle('dark', next)
      return next
    })
  }

  const closeMobilePanel = (open: boolean) => {
    if (!open) setMobilePanel('none')
  }

  const closeStage = () => {
    if (selectedHistory) setSelectedHistoryId(null)
    else setActiveImage(null)
  }

  function commitLibraryModel(e: ModelEntry, arch: ArchitectureInfo) {
    if (arch.id !== genParams.architecture) handleArchitectureChange(arch)
    if (arch.lora_folder === e.folder) {
      const lora = { file: e.name, weight: e.meta.preferred_weight ?? 1 }
      setGenParams((p) => ({ ...p, loras: [...(p.loras ?? []).filter((l) => l.file !== e.name), lora] }))
    } else {
      const slot = arch.slots.find((s) => s.folder === e.folder)
      const defaultPrompt = (e.meta.default_prompt || e.meta.trigger_words?.join(', ') || '').trim()
      if (slot) {
        setGenParams((p) => ({ ...p, components: { ...p.components, [slot.key]: e.name } }))
      }
      if (defaultPrompt) {
        setPrompt((cur) => (cur.trim() ? cur : defaultPrompt))
      }
    }
    triggerFeedback('model', {
      modelKey: entryKey(e),
      toastField: e.name.replace(/\.safetensors$/i, ''),
    })
  }

  function applyLibraryModel(e: ModelEntry) {
    const archs = models.data?.architectures ?? []
    const arch = [activeArch, ...archs].find(
      (a) => a && (a.lora_folder === e.folder || a.slots.some((s) => s.folder === e.folder)),
    )
    if (!arch) return
    if (arch.id !== genParams.architecture) {
      setPendingArchSwitch({ entry: e, targetArch: arch })
      return
    }
    commitLibraryModel(e, arch)
  }

  function handleModelDeleted(e: ModelEntry) {
    qc.setQueryData<ModelsCatalog>(['models'], (prev) =>
      prev
        ? {
            ...prev,
            files: {
              ...prev.files,
              [e.folder]: (prev.files[e.folder] ?? []).filter((f) => f !== e.name),
            },
          }
        : prev,
    )
    setPendingArchSwitch((cur) => (cur && entryKey(cur.entry) === entryKey(e) ? null : cur))
    setGenParams((p) => {
      const arch = models.data?.architectures.find((a) => a.id === p.architecture)
      if (!arch) return p
      let componentsChanged = false
      const nextComponents = { ...p.components }
      for (const slot of arch.slots) {
        if (slot.folder === e.folder && nextComponents[slot.key] === e.name) {
          delete nextComponents[slot.key]
          componentsChanged = true
        }
      }
      const nextLoras =
        arch.lora_folder === e.folder ? (p.loras ?? []).filter((l) => l.file !== e.name) : p.loras
      const lorasChanged = (nextLoras?.length ?? 0) !== (p.loras?.length ?? 0)
      if (!componentsChanged && !lorasChanged) return p
      return {
        ...p,
        ...(componentsChanged ? { components: nextComponents } : {}),
        ...(lorasChanged ? { loras: nextLoras } : {}),
      }
    })
  }

  function insertIntoPrompt(text: string) {
    setPrompt((cur) => {
      const base = cur.replace(/[\s,]+$/, '')
      return base ? `${base}, ${text}` : text
    })
    triggerFeedback('prompt')
  }

  const modelsNode =
    navSection === 'models' ? (
      <Suspense fallback={<Loader2 className="mx-auto mt-6 size-4 animate-spin text-muted-foreground" />}>
        <ModelLibrary
          architectures={models.data?.architectures ?? []}
          downloads={downloads}
          identifyAll={identifyAll}
          currentImageId={(selectedHistory ?? activeImage)?.id ?? null}
          appliedModelKey={recentlyAppliedModel}
          onUse={applyLibraryModel}
          onDeleted={handleModelDeleted}
          onInsertPrompt={insertIntoPrompt}
        />
      </Suspense>
    ) : null

  const displayError =
    submitError ?? (job?.status === 'error' ? (job.error ?? t('generationFailed')) : null)

  let settingsError: string | null = null
  if (settingsMutation.isError) {
    settingsError = String(settingsMutation.error)
  } else if (settingsQuery.isError) {
    settingsError = String(settingsQuery.error)
  }

  const handleSizeChange = (width: number, height: number) =>
    setGenParams((p) => ({ ...p, width, height }))
  const handleRefreshModels = () => void refetchModels()
  const handleSystemSettingsChange = (next: SystemSettings) => saveSettings(next)
  const settingsDisabled =
    settingsQuery.isLoading || settingsQuery.isError || settingsMutation.isPending

  const navSidebar = (
    <NavSidebar
      section={navSection}
      onSectionChange={setNavSection}
      images={imageList}
      isLoading={images.isLoading}
      selectedId={selectedHistoryId}
      onDelete={handleDeleteImage}
      models={modelsNode}
      onSelect={(id) => {
        setSelectedHistoryId((cur) => (cur === id ? null : id))
        setMobilePanel('none')
      }}
      onClose={isDesktop ? undefined : () => setMobilePanel('none')}
      className={isDesktop ? undefined : 'max-w-full'}
    />
  )

  const settingsSidebar = (
    <SettingsSidebar
      params={effectiveGenParams}
      onChange={set}
      onSizeChange={handleSizeChange}
      lockedRatio={lockedRatio}
      onLockedRatioChange={setLockedRatio}
      catalog={models.data}
      onRefreshModels={handleRefreshModels}
      isRefreshingModels={models.isFetching}
      onArchitectureChange={handleArchitectureChange}
      onComponentChange={handleComponentChange}
      deviceInfo={health.data}
      healthError={health.isError}
      systemSettings={systemSettings}
      onSystemSettingsChange={handleSystemSettingsChange}
      settingsDisabled={settingsDisabled}
      settingsError={settingsError}
      highlightedField={recentlyApplied}
      darkMode={darkMode}
      onToggleDarkMode={toggleDarkMode}
      activeTab={settingsTab}
      onTabChange={setSettingsTab}
      onClose={isDesktop ? undefined : () => setMobilePanel('none')}
      className={isDesktop ? undefined : 'w-full border-l-0'}
    />
  )

  const activeSummary = `${activeArch?.label ?? genParams.architecture} · ${genParams.width}×${genParams.height}`

  return (
    <div className="flex h-dvh w-screen flex-col overflow-hidden bg-background text-foreground desktop:flex-row">
      {isDesktop && navSidebar}

      <GenerationStage
        image={selectedHistory ?? activeImage}
        isHistory={selectedHistory !== null}
        busy={busy}
        job={job}
        activeSummary={activeSummary}
        inspector={
          isDesktop &&
          selectedHistory &&
          inspectorOpen && (
            <HistoryInspectorPanel
              image={selectedHistory}
              recentlyApplied={recentlyApplied}
              applicableSampler={matchHistorySampler(selectedHistory, activeArch)}
              optionDefaults={activeArch?.defaults}
              onApplyFields={applyFields}
              onApplyModel={applyModel}
              onApplySize={applySize}
              onApplyAll={applyAll}
              onClose={() => setInspectorOpen(false)}
              className="absolute top-14 bottom-[calc(var(--prompt-bar-space,8rem)+0.75rem)] left-3 z-10 flex h-auto w-72 max-w-[calc(100%-1.5rem)] rounded-xl border bg-background/90 shadow-xl backdrop-blur-xl dark:bg-card/90"
            />
          )
        }
        onClose={closeStage}
        onDelete={handleDeleteImage}
        onNavigate={navigateHistory}
        onOpenInspector={() => {
          if (isDesktop) setInspectorOpen((o) => !o)
          else setMobilePanel('inspector')
        }}
        onOpenMobileMenu={() => setMobilePanel('menu')}
        onOpenMobileSettings={() => setMobilePanel('settings')}
        promptBarProps={{
          prompt,
          negativePrompt,
          onPromptChange: setPrompt,
          onNegativePromptChange: setNegativePrompt,
          negativeOffReason: ignoresNegativePrompt(genParams.architecture, genParams.cfg)
            ? t('negativeNoEffect', { cfg: genParams.cfg })
            : null,
          mode: promptMode,
          onModeChange: setPromptMode,
          showNegative,
          onShowNegativeChange: setShowNegative,
          busy,
          progress,
          statusText,
          statusDetail,
          error: displayError,
          onDismissError: () => {
            setSubmitError(null)
            if (job?.status === 'error') setJob(null)
          },
          onGenerate: generate,
          submitting,
          cancelling,
          onCancel: () => {
            if (!job || cancelling) return
            const id = job.id
            setCancellingId(id)
            cancelJob(id).catch((e) => {
              setCancellingId((cur) => (cur === id ? null : cur))
              setSubmitError(String(e))
            })
          },
          highlightField: recentlyApplied,
        }}
      />

      {isDesktop && settingsSidebar}

      {!isDesktop && (
        <>
          <Sheet open={mobilePanel === 'menu'} onOpenChange={closeMobilePanel}>
            <SheetContent
              side="left"
              showCloseButton={false}
              aria-label={t('menu')}
              className={`${MOBILE_SHEET_CLASS} max-w-[85vw] pl-[env(safe-area-inset-left)] data-[side=left]:w-auto`}
            >
              {navSidebar}
            </SheetContent>
          </Sheet>

          <Sheet
            open={mobilePanel === 'inspector' && selectedHistory !== null}
            onOpenChange={closeMobilePanel}
          >
            <SheetContent
              side="left"
              showCloseButton={false}
              aria-label={t('pastImageParams')}
              className={`${MOBILE_SHEET_CLASS} max-w-[85vw] pl-[env(safe-area-inset-left)] data-[side=left]:w-80`}
            >
              {selectedHistory && (
                <HistoryInspectorPanel
                  image={selectedHistory}
                  recentlyApplied={recentlyApplied}
                  applicableSampler={matchHistorySampler(selectedHistory, activeArch)}
                  optionDefaults={activeArch?.defaults}
                  onApplyFields={applyFields}
                  onApplyModel={applyModel}
                  onApplySize={applySize}
                  onApplyAll={applyAll}
                  onClose={() => setMobilePanel('none')}
                  className="w-full border-r-0"
                />
              )}
            </SheetContent>
          </Sheet>

          <Sheet open={mobilePanel === 'settings'} onOpenChange={closeMobilePanel}>
            <SheetContent
              side="right"
              showCloseButton={false}
              aria-label={t('settings')}
              className={`${MOBILE_SHEET_CLASS} max-w-[85vw] pr-[env(safe-area-inset-right)] data-[side=right]:w-80`}
            >
              {settingsSidebar}
            </SheetContent>
          </Sheet>
        </>
      )}

      {mobileToast && (
        <output
          aria-live="polite"
          className="pointer-events-none fixed top-[max(4rem,calc(env(safe-area-inset-top)+3.25rem))] left-1/2 z-[60] flex max-w-[calc(100vw-2rem)] -translate-x-1/2 items-center gap-1.5 rounded-full border border-border/80 bg-background/95 px-3.5 py-1.5 text-xs font-medium shadow-lg backdrop-blur-md animate-in fade-in-0 zoom-in-95 duration-150 desktop:hidden dark:bg-card/95"
        >
          <Check className="size-3.5 shrink-0 text-emerald-500" />
          <span className="truncate">{mobileToast}</span>
        </output>
      )}

      <AlertDialog
        open={pendingDeleteId !== null}
        onOpenChange={(open) => {
          if (!open && !deleteImageMutation.isPending) setPendingDeleteId(null)
        }}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>{t('deleteImageTitle')}</AlertDialogTitle>
            <AlertDialogDescription>{t('deleteImageDesc')}</AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel disabled={deleteImageMutation.isPending}>{t('cancel')}</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              disabled={deleteImageMutation.isPending}
              onClick={() => {
                if (pendingDeleteId) runDeleteImage(pendingDeleteId)
              }}
            >
              {deleteImageMutation.isPending ? t('deleting') : t('delete')}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>

      <AlertDialog
        open={pendingArchSwitch !== null}
        onOpenChange={(open) => {
          if (!open) setPendingArchSwitch(null)
        }}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>{t('switchArchTitle')}</AlertDialogTitle>
            <AlertDialogDescription>
              {pendingArchSwitch &&
                t('switchArchDesc', {
                  name: pendingArchSwitch.entry.name.replace(/\.safetensors$/i, ''),
                  target: pendingArchSwitch.targetArch.label,
                  current: activeArch?.label ?? genParams.architecture,
                })}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>{t('cancel')}</AlertDialogCancel>
            <AlertDialogAction
              onClick={() => {
                if (pendingArchSwitch) {
                  commitLibraryModel(pendingArchSwitch.entry, pendingArchSwitch.targetArch)
                  setPendingArchSwitch(null)
                }
              }}
            >
              {t('switchArchConfirm')}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  )
}
