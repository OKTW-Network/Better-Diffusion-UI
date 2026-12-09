import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Check, History, X } from 'lucide-react'
import { useEffect, useRef, useState, type ReactNode } from 'react'
import { flushSync } from 'react-dom'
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
  imageUrl,
  jobEventsUrl,
  SAMPLING_OPTION_KEYS,
  updateSettings,
  type ArchitectureInfo,
  type GenerateParams,
  type ImageMeta,
  type Job,
  type ModelsCatalog,
  type SystemSettings,
} from '@/api/client'
import { GenerationStage } from '@/components/GenerationStage'
import { HistoryImageContextMenu } from '@/components/HistoryImageContextMenu'
import { VirtualThumbList } from '@/components/VirtualThumbList'
import { HistoryInspectorPanel } from '@/components/HistoryInspectorPanel'
import { HistorySidebar } from '@/components/HistorySidebar'
import { HistoryStage } from '@/components/HistoryStage'
import { SettingsSidebar } from '@/components/SettingsSidebar'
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
import { Button } from '@/components/ui/button'
import { Sheet, SheetContent, SheetTitle } from '@/components/ui/sheet'
import i18n, { phaseText } from '@/i18n'
import { loadSessionState, saveSessionState } from '@/lib/sessionState'
import { availableSamplers, availableSchedules, clampDimension } from '@/lib/utils'
import type { PromptMode, SettingsTab } from '@/types'

const EMPTY_IMAGES: ImageMeta[] = []
const MOBILE_LOADING_SLOTS = [0, 1, 2, 3]
const MOBILE_SHEET_CLASS =
  'gap-0 bg-background pt-[env(safe-area-inset-top)] pb-[env(safe-area-inset-bottom)] overscroll-contain desktop:hidden'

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

function archDefaults(arch: ArchitectureInfo, p: GenerateParams) {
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

type MobilePanel = 'none' | 'history' | 'settings' | 'inspector'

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

function withLayoutTransition(update: () => void) {
  if (!document.startViewTransition || matchMedia('(prefers-reduced-motion: reduce)').matches) {
    update()
    return
  }
  nameVisibleHistoryThumbs()
  document.startViewTransition(() => {
    flushSync(update)
    nameVisibleHistoryThumbs()
  })
}

function nameVisibleHistoryThumbs() {
  for (const list of document.querySelectorAll<HTMLElement>('[data-history-list]')) {
    const box = list.getBoundingClientRect()
    for (const el of list.querySelectorAll<HTMLElement>('[data-history-thumb]')) {
      const r = el.getBoundingClientRect()
      const visible =
        r.width > 0 &&
        r.left >= box.left - 1 &&
        r.right <= box.right + 1 &&
        r.top >= box.top - 1 &&
        r.bottom <= box.bottom + 1
      el.style.viewTransitionName = visible ? `history-${el.dataset.historyThumb}` : 'none'
    }
  }
}

export default function App() {
  const { t } = useTranslation()
  const qc = useQueryClient()
  const health = useQuery({
    queryKey: ['health'],
    queryFn: getHealth,
    refetchInterval: 5000,
    retry: false,
  })
  const settingsQuery = useQuery({ queryKey: ['settings'], queryFn: getSettings })
  const models = useQuery({ queryKey: ['models'], queryFn: getModels })
  const images = useQuery({ queryKey: ['images'], queryFn: getImages })

  useEffect(() => {
    if (health.isSuccess) void qc.refetchQueries({ predicate: (q) => q.state.status === 'error' })
  }, [health.isSuccess, qc])
  useEffect(() => {
    if (health.error?.message.startsWith('401')) location.reload()
  }, [health.error])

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
  const handleDeleteImage = (id: string) => setPendingDeleteId(id)
  const systemSettings: SystemSettings =
    settingsMutation.isPending && settingsMutation.variables
      ? settingsMutation.variables
      : (settingsQuery.data ?? {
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

  const [initialSession] = useState(loadSessionState)
  const [params, setParams] = useState<GenerateParams>(initialSession.params)
  const [job, setJob] = useState<Job | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const [cancellingId, setCancellingId] = useState<string | null>(null)
  const [submitError, setSubmitError] = useState<string | null>(null)
  const [activeImage, setActiveImage] = useState<ImageMeta | null>(null)
  const [selectedHistoryId, setSelectedHistoryId] = useState<string | null>(null)
  const [pendingDeleteId, setPendingDeleteId] = useState<string | null>(null)
  const [lockedRatio, setLockedRatio] = useState<number | null>(initialSession.lockedRatio)
  const [promptMode, setPromptMode] = useState<PromptMode>(initialSession.promptMode)
  const [showNegative, setShowNegative] = useState(initialSession.showNegative)
  const [recentlyApplied, setRecentlyApplied] = useState<string | null>(null)
  const [darkMode, setDarkMode] = useState(() =>
    document.documentElement.classList.contains('dark'),
  )
  const [settingsTab, setSettingsTab] = useState<SettingsTab>(initialSession.settingsTab)
  const [mobilePanel, setMobilePanel] = useState<MobilePanel>('none')
  const [mobileToast, setMobileToast] = useState<string | null>(null)

  const submittingRef = useRef(false)
  const feedbackTimerRef = useRef<number | null>(null)
  const toastTimerRef = useRef<number | null>(null)

  const [restoringJobId, setRestoringJobId] = useState(initialSession.jobId)
  const activeJobId = job && !FINAL.includes(job.status) ? job.id : restoringJobId
  useEffect(() => {
    saveSessionState({
      params,
      lockedRatio,
      promptMode,
      showNegative,
      settingsTab,
      darkMode,
      jobId: activeJobId,
    })
  }, [params, lockedRatio, promptMode, showNegative, settingsTab, darkMode, activeJobId])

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

  const activeArch = models.data?.architectures.find((a) => a.id === params.architecture)
  const effectiveComponents: Record<string, string> = { ...params.components }
  if (models.data && activeArch) {
    for (const slot of activeArch.slots) {
      if (slot.required && !(slot.key in effectiveComponents)) {
        const picked = defaultComponentForSlot(slot, models.data.files)
        if (picked) effectiveComponents[slot.key] = picked
      }
    }
  }
  const effectiveSampler = resolveSamplerForArch(params.sampler, activeArch, params.prediction)
  const effectiveParams: GenerateParams = {
    ...params,
    components: effectiveComponents,
    sampler: effectiveSampler,
    scheduler: resolveSchedulerForArch(effectiveSampler, params.scheduler, activeArch, params.prediction),
  }

  const set = <K extends keyof GenerateParams>(k: K, v: GenerateParams[K]) =>
    setParams((p) => ({ ...p, [k]: v }))

  const imageList = images.data ?? EMPTY_IMAGES
  const selectedHistory = selectedHistoryId
    ? (imageList.find((m) => m.id === selectedHistoryId) ?? null)
    : null
  const isSplit = selectedHistory !== null
  const currentImage = activeImage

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
      setJob(j)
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
  useEffect(() => {
    const mq = window.matchMedia('(min-width: 768px) and (min-height: 500px)')
    const onChange = (e: MediaQueryListEvent) => {
      if (e.matches) setMobilePanel('none')
    }
    mq.addEventListener('change', onChange)
    return () => mq.removeEventListener('change', onChange)
  }, [])

  // Keyboard shortcuts while inspecting history
  useEffect(() => {
    if (!isSplit || !selectedHistory || pendingDeleteId !== null || mobilePanel !== 'none') return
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
        withLayoutTransition(() => setSelectedHistoryId(null))
        return
      }
      const idx = imageList.findIndex((m) => m.id === selectedHistory.id)
      if (idx < 0) return
      if (e.key === 'ArrowLeft' && idx > 0) {
        e.preventDefault()
        setSelectedHistoryId(imageList[idx - 1].id)
      } else if (e.key === 'ArrowRight' && idx < imageList.length - 1) {
        e.preventDefault()
        setSelectedHistoryId(imageList[idx + 1].id)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [isSplit, selectedHistory, imageList, pendingDeleteId, mobilePanel])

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

  function triggerFeedback(key: string) {
    if (key !== 'prompt' && key !== 'negative_prompt') {
      setSettingsTab('generation')
    }
    if (feedbackTimerRef.current !== null) {
      window.clearTimeout(feedbackTimerRef.current)
    }
    setRecentlyApplied(key)
    feedbackTimerRef.current = window.setTimeout(() => {
      setRecentlyApplied(null)
      feedbackTimerRef.current = null
    }, 1200)
    if (mobilePanel === 'inspector' && key !== 'all') {
      const label = FIELD_LABELS[key as keyof typeof FIELD_LABELS]
      showMobileToast(t('appliedField', { field: label ? t(label) : key }))
    }
  }

  function handleArchitectureChange(arch: ArchitectureInfo) {
    const files = models.data?.files
    setParams((p) => {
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
    setParams((p) => ({
      ...p,
      components: { ...p.components, [slotKey]: value },
    }))
  }

  function applyFields(patch: Partial<GenerateParams>, feedbackKey: string) {
    setParams((p) => ({ ...p, ...patch }))
    if (patch.negative_prompt?.trim()) {
      setShowNegative(true)
    }
    triggerFeedback(feedbackKey)
  }

  function applyModel(m: ImageMeta) {
    const targetArch = models.data?.architectures.find((a) => a.id === m.architecture)
    if (!targetArch) return
    setParams((p) => {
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
    setParams((p) => ({ ...p, width, height }))
    setLockedRatio((r) => (r !== null && width > 0 && height > 0 ? width / height : r))
    triggerFeedback('size')
  }

  function applyAll(m: ImageMeta) {
    const targetArch = models.data?.architectures.find((a) => a.id === m.architecture)
    const sampling = matchHistorySampler(m, targetArch)
    setParams((p) => ({
      ...p,
      architecture: m.architecture,
      components: { ...m.components },
      loras: m.loras ?? [],
      prompt: m.prompt,
      negative_prompt: m.negative_prompt,
      width: m.width,
      height: m.height,
      steps: m.steps,
      cfg: m.cfg,
      sampler: sampling?.sampler ?? resolveSamplerForArch(null, targetArch),
      scheduler: sampling?.scheduler ?? null,
      ...pickSamplingOptions(m),
      seed: m.seed,
    }))
    setLockedRatio((r) => (r !== null && m.width > 0 && m.height > 0 ? m.width / m.height : r))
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

  async function generate() {
    if (busy || submittingRef.current) return
    if (!params.prompt.trim()) {
      if (promptMode === 'collapsed') setPromptMode('default')
      setSubmitError(t('enterPromptFirst'))
      return
    }
    const missingSlot = activeArch?.slots.find(
      (s) => s.required && !(effectiveParams.components?.[s.key] ?? '').trim(),
    )
    if (missingSlot) {
      setSubmitError(t('selectSlotFirst', { slot: missingSlot.label }))
      return
    }

    const cleanedComponents: Record<string, string> = {}
    for (const [k, v] of Object.entries(effectiveParams.components ?? {})) {
      if (v.trim()) cleanedComponents[k] = v.trim()
    }

    setSubmitError(null)
    const mult = activeArch?.dimension_multiple ?? 8
    const sanitized: GenerateParams = {
      ...effectiveParams,
      components: cleanedComponents,
      width: clampDimension(params.width, mult),
      height: clampDimension(params.height, mult),
      steps: Math.round(Math.min(150, Math.max(1, Number.isFinite(params.steps) ? params.steps : 1))),
      cfg: Math.min(30, Math.max(0, Number.isFinite(params.cfg) ? params.cfg : 0)),
      seed: params.seed == null ? null : String(params.seed),
    }
    setParams(sanitized)
    submittingRef.current = true
    setSubmitting(true)
    try {
      setJob(await createJob(sanitized))
    } catch (e) {
      setSubmitError(String(e))
    } finally {
      submittingRef.current = false
      setSubmitting(false)
    }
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

  const closeSplit = () => {
    withLayoutTransition(() => setSelectedHistoryId(null))
    if (mobilePanel === 'inspector') setMobilePanel('none')
  }

  const displayError =
    submitError ?? (job?.status === 'error' ? (job.error ?? t('generationFailed')) : null)

  let settingsError: string | null = null
  if (settingsMutation.isError) {
    settingsError = String(settingsMutation.error)
  } else if (settingsQuery.isError) {
    settingsError = String(settingsQuery.error)
  }

  const settingsSidebarProps = {
    params: effectiveParams,
    onChange: set,
    onSizeChange: (width: number, height: number) => setParams((p) => ({ ...p, width, height })),
    lockedRatio,
    onLockedRatioChange: setLockedRatio,
    catalog: models.data,
    onRefreshModels: () => void models.refetch(),
    isRefreshingModels: models.isFetching,
    onArchitectureChange: handleArchitectureChange,
    onComponentChange: handleComponentChange,
    deviceInfo: health.data,
    healthError: health.isError,
    systemSettings,
    onSystemSettingsChange: (next: SystemSettings) => settingsMutation.mutate(next),
    settingsDisabled:
      settingsQuery.isLoading || settingsQuery.isError || settingsMutation.isPending,
    settingsError,
    highlightedField: recentlyApplied,
    darkMode,
    onToggleDarkMode: toggleDarkMode,
    activeTab: settingsTab,
    onTabChange: setSettingsTab,
  }

  const activeSummary = `${activeArch?.label ?? params.architecture} · ${params.width}×${params.height}`

  let mobileHistoryContent: ReactNode
  if (images.isLoading && imageList.length === 0) {
    mobileHistoryContent = (
      <div
        aria-busy="true"
        className="thin-scrollbar grid flex-1 auto-rows-max grid-cols-2 content-start gap-2 overflow-y-auto p-3"
      >
        {MOBILE_LOADING_SLOTS.map((slot) => (
          <div
            key={slot}
            className="aspect-square animate-pulse rounded-lg border border-border/40 bg-muted/50"
          />
        ))}
        <span className="sr-only">{t('loadingHistory')}</span>
      </div>
    )
  } else if (imageList.length === 0) {
    mobileHistoryContent = (
      <div className="thin-scrollbar flex min-h-0 flex-1 flex-col overflow-y-auto p-5 text-center">
        <div className="my-auto flex w-full flex-col items-center gap-3 rounded-2xl border border-dashed border-border/80 bg-muted/20 px-5 py-8">
          <div className="flex size-11 items-center justify-center rounded-full bg-muted text-muted-foreground">
            <History className="size-5" aria-hidden="true" />
          </div>
          <div className="grid gap-1">
            <p className="text-sm font-medium">{t('noHistoryYet')}</p>
            <p className="text-xs leading-relaxed text-muted-foreground">{t('historyEmptyHint')}</p>
          </div>
        </div>
      </div>
    )
  } else {
    mobileHistoryContent = (
      <VirtualThumbList
        items={imageList}
        getKey={(m) => m.id}
        columns={2}
        gap={8}
        padding={12}
        estimateSize={128}
        className="thin-scrollbar flex-1 overflow-y-auto px-3"
      >
        {(m) => (
          <HistoryImageContextMenu
            key={m.id}
            imageId={m.id}
            onDelete={() => handleDeleteImage(m.id)}
          >
            <button
              type="button"
              onClick={() => {
                setSelectedHistoryId(m.id)
                setMobilePanel('none')
              }}
              className="aspect-square overflow-hidden rounded-lg border border-border/70"
            >
              <img
                src={imageUrl(m.id)}
                alt={m.prompt}
                loading="lazy"
                className="h-full w-full object-cover"
              />
            </button>
          </HistoryImageContextMenu>
        )}
      </VirtualThumbList>
    )
  }

  return (
    <div className="flex h-dvh w-screen flex-col overflow-hidden bg-background text-foreground desktop:flex-row">
      <div className="contents">
        {isSplit && selectedHistory ? (
          <>
            <div className="hidden h-full min-h-0 desktop:flex">
              <HistoryInspectorPanel
                image={selectedHistory}
                recentlyApplied={recentlyApplied}
                applicableSampler={matchHistorySampler(selectedHistory, activeArch)}
                optionDefaults={activeArch?.defaults}
                onApplyFields={applyFields}
                onApplyModel={applyModel}
                onApplySize={applySize}
                onApplyAll={applyAll}
              />
            </div>
            <HistoryStage
              images={imageList}
              selected={selectedHistory}
              onSelect={setSelectedHistoryId}
              onDelete={handleDeleteImage}
              onClose={closeSplit}
              onOpenMobileInspector={() => setMobilePanel('inspector')}
            />
          </>
        ) : (
          <HistorySidebar
            images={imageList}
            isLoading={images.isLoading}
            onSelect={(id) => withLayoutTransition(() => setSelectedHistoryId(id))}
            onDelete={handleDeleteImage}
          />
        )}
      </div>

      <GenerationStage
        key="gen-stage"
        currentImage={currentImage}
        isSplit={isSplit}
        busy={busy}
        job={job}
        activeSummary={activeSummary}
        className={isSplit ? 'hidden desktop:flex' : undefined}
        onOpenMobileHistory={() => setMobilePanel('history')}
        onOpenMobileSettings={() => setMobilePanel('settings')}
        promptBarProps={{
          prompt: params.prompt,
          negativePrompt: params.negative_prompt,
          onPromptChange: (v) => set('prompt', v),
          onNegativePromptChange: (v) => set('negative_prompt', v),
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

      <div className="hidden h-full min-h-0 desktop:flex">
        <SettingsSidebar key="settings" {...settingsSidebarProps} compact={isSplit} />
      </div>

      <Sheet open={mobilePanel === 'history'} onOpenChange={closeMobilePanel}>
        <SheetContent
          side="left"
          showCloseButton={false}
          className={`${MOBILE_SHEET_CLASS} max-w-[85vw] pl-[env(safe-area-inset-left)] data-[side=left]:w-72`}
        >
          <div className="flex items-center justify-between border-b px-4 py-3">
            <SheetTitle className="text-sm font-semibold">{t('history')}</SheetTitle>
            <Button
              type="button"
              variant="ghost"
              size="icon-sm"
              aria-label={t('closeHistory')}
              title={t('closeHistory')}
              className="size-9"
              onClick={() => setMobilePanel('none')}
            >
              <X />
            </Button>
          </div>
          {mobileHistoryContent}
        </SheetContent>
      </Sheet>

      <Sheet open={mobilePanel === 'inspector' && selectedHistory !== null} onOpenChange={closeMobilePanel}>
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
          <SettingsSidebar
            {...settingsSidebarProps}
            onClose={() => setMobilePanel('none')}
            className="w-full border-l-0"
          />
        </SheetContent>
      </Sheet>

      {mobileToast && (
        <output
          aria-live="polite"
          className="pointer-events-none fixed top-[max(4rem,calc(env(safe-area-inset-top)+3.25rem))] left-1/2 z-[60] flex -translate-x-1/2 items-center gap-1.5 rounded-full border border-border/80 bg-background/95 px-3.5 py-1.5 text-xs font-medium shadow-lg backdrop-blur-md animate-in fade-in-0 zoom-in-95 duration-150 desktop:hidden dark:bg-card/95"
        >
          <Check className="size-3.5 text-emerald-500" />
          <span>{mobileToast}</span>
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
                if (pendingDeleteId) deleteImageMutation.mutate(pendingDeleteId)
              }}
            >
              {deleteImageMutation.isPending ? t('deleting') : t('delete')}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  )
}
