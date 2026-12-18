import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Check, Loader2 } from 'lucide-react'
import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react'
import { useTranslation } from 'react-i18next'
import {
  deleteImage,
  getHealth,
  getImages,
  getModels,
  type ArchitectureInfo,
  type GenerateParams,
  type ImageMeta,
  type ModelEntry,
  type ModelsCatalog,
} from '@/api/client'
import { HEALTH_KEY, IMAGES_KEY, MODELS_KEY } from '@/api/queryKeys'
import type { PromptMode } from '@/components/FloatingPromptBar'
import { GenerationStage } from '@/components/GenerationStage'
import { NavSidebar, type NavSection } from '@/components/NavSidebar'
import { ParamsInspectorPanel, type InspectedParams } from '@/components/ParamsInspectorPanel'
import { SettingsSidebar, type SettingsTab } from '@/components/SettingsSidebar'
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
import { useGenerationJob } from '@/hooks/useGenerationJob'
import { entryKey, useIdentifyAll } from '@/hooks/useModelActions'
import {
  archDefaults,
  clampDimension,
  defaultComponentForSlot,
  ignoresNegativePrompt,
  matchHistorySampler,
  pickSamplingOptions,
  removeDeletedModel,
  resolveAspectRatio,
  resolveSamplerForArch,
  resolveScheduleForArch,
  setModelComponent,
  type GenerationSettings,
} from '@/lib/generation'
import { tidyPrompt, type PromptAssistSettings } from '@/lib/promptAssist'
import { loadSessionState, saveSessionState } from '@/lib/sessionState'
import { stripSafetensorsExt } from '@/lib/utils'

const ModelLibrary = lazy(() =>
  import('@/components/ModelLibrary').then((m) => ({ default: m.ModelLibrary })),
)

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
  // device info only; whether the backend is reachable comes from the /api/events connection
  const health = useQuery({ queryKey: HEALTH_KEY, queryFn: getHealth, staleTime: Infinity, retry: false })
  // /api/events keeps history fresh; no refetch on window focus (the history rescans every image).
  // Models keep it: files can be copied into the model folders by hand
  const catalog = useQuery({ queryKey: MODELS_KEY, queryFn: getModels })
  const images = useQuery({ queryKey: IMAGES_KEY, queryFn: getImages, staleTime: Infinity })
  const identifyAll = useIdentifyAll()
  const { refetch: refetchModels } = catalog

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
  const [historyInspectorOpen, setHistoryInspectorOpen] = useState(true)
  const [liveInspectorOpen, setLiveInspectorOpen] = useState(false)
  const [mobileToast, setMobileToast] = useState<string | null>(null)

  const feedbackTimerRef = useRef<number | null>(null)
  const toastTimerRef = useRef<number | null>(null)

  const generation = useGenerationJob({
    initialJobId: initialSession.jobId,
    onJobImage: setActiveImage,
    onImageDeleted: (id) => setActiveImage((cur) => (cur?.id === id ? null : cur)),
  })
  const { reportError } = generation

  const deleteImageMutation = useMutation({
    mutationFn: deleteImage,
    onSuccess: (_, id) => {
      const currentList = qc.getQueryData<ImageMeta[]>(IMAGES_KEY) ?? EMPTY_IMAGES
      const idx = currentList.findIndex((m) => m.id === id)
      const nextList = currentList.filter((m) => m.id !== id)
      qc.setQueryData(IMAGES_KEY, nextList)
      setActiveImage((cur) => (cur?.id === id ? null : cur))
      setSelectedHistoryId((cur) => {
        if (cur !== id) return cur
        const fallback = nextList[idx] ?? nextList[idx - 1]
        return fallback ? fallback.id : null
      })
    },
    onError: (err) => {
      reportError(String(err))
      void qc.invalidateQueries({ queryKey: IMAGES_KEY })
    },
    onSettled: () => setPendingDeleteId(null),
  })
  const { mutate: runDeleteImage } = deleteImageMutation
  const handleDeleteImage = (id: string) => setPendingDeleteId(id)

  useEffect(() => {
    saveSessionState({
      params: { ...genParams, prompt, negative_prompt: negativePrompt },
      lockedRatio,
      promptMode,
      showNegative,
      settingsTab,
      darkMode,
      jobId: generation.activeJobId,
    })
  }, [genParams, prompt, negativePrompt, lockedRatio, promptMode, showNegative, settingsTab, darkMode, generation.activeJobId])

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

  const activeArch = catalog.data?.architectures.find((a) => a.id === genParams.architecture)
  const effectiveGenParams: GenerationSettings = useMemo(() => {
    const effectiveComponents: Record<string, string> = { ...genParams.components }
    if (catalog.data && activeArch) {
      for (const slot of activeArch.slots) {
        if (slot.required && !(slot.key in effectiveComponents)) {
          const picked = defaultComponentForSlot(slot, catalog.data.files)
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
  }, [genParams, catalog.data, activeArch])

  const set = <K extends keyof GenerationSettings>(k: K, v: GenerationSettings[K]) =>
    setGenParams((p) => ({ ...p, [k]: v }))

  const imageList = images.data ?? EMPTY_IMAGES
  const selectedHistory = selectedHistoryId
    ? (imageList.find((m) => m.id === selectedHistoryId) ?? null)
    : null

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
    const files = catalog.data?.files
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
    setGenParams((p) => setModelComponent(p, slotKey, value))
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

  function applyModel(m: InspectedParams) {
    const targetArch = catalog.data?.architectures.find((a) => a.id === m.architecture)
    if (!targetArch) return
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

  function applyAll(m: InspectedParams) {
    const targetArch = catalog.data?.architectures.find((a) => a.id === m.architecture)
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

  function generate(assistSettings: PromptAssistSettings) {
    if (generation.busy || generation.disconnected || generation.submitting) return
    const tidiedPrompt = tidyPrompt(prompt, assistSettings)
    const tidiedNegative = tidyPrompt(negativePrompt, assistSettings)
    if (!tidiedPrompt.trim()) {
      if (promptMode === 'collapsed') setPromptMode('default')
      generation.reportError(t('enterPromptFirst'))
      return
    }
    const missingSlot = activeArch?.slots.find(
      (s) => s.required && !(effectiveGenParams.components?.[s.key] ?? '').trim(),
    )
    if (missingSlot) {
      generation.reportError(t('selectSlotFirst', { slot: missingSlot.label }))
      return
    }

    const cleanedComponents: Record<string, string> = {}
    for (const [k, v] of Object.entries(effectiveGenParams.components ?? {})) {
      if (v.trim()) cleanedComponents[k] = v.trim()
    }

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
    void generation.submit(sanitized)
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
        setGenParams((p) => setModelComponent(p, slot.key, e.name))
      }
      if (defaultPrompt) {
        setPrompt((cur) => (cur.trim() ? cur : defaultPrompt))
      }
    }
    triggerFeedback('model', {
      modelKey: entryKey(e),
      toastField: stripSafetensorsExt(e.name),
    })
  }

  function applyLibraryModel(e: ModelEntry) {
    const archs = catalog.data?.architectures ?? []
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
    qc.setQueryData<ModelsCatalog>(MODELS_KEY, (prev) =>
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
      const arch = catalog.data?.architectures.find((a) => a.id === p.architecture)
      return arch ? removeDeletedModel(p, arch, e.folder, e.name, catalog.data?.files) : p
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
          architectures={catalog.data?.architectures ?? []}
          identifyAll={identifyAll}
          currentImageId={(selectedHistory ?? activeImage)?.id ?? null}
          appliedModelKey={recentlyAppliedModel}
          onUse={applyLibraryModel}
          onDeleted={handleModelDeleted}
          onInsertPrompt={insertIntoPrompt}
        />
      </Suspense>
    ) : null

  const handleSizeChange = (width: number, height: number) =>
    setGenParams((p) => ({ ...p, width, height }))
  const handleRefreshModels = () => void refetchModels()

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
      catalog={catalog.data}
      onRefreshModels={handleRefreshModels}
      isRefreshingModels={catalog.isFetching}
      onArchitectureChange={handleArchitectureChange}
      onComponentChange={handleComponentChange}
      deviceInfo={health.data}
      serverOffline={generation.connectionStatus === 'offline'}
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
  const stageImage = selectedHistory ?? activeImage
  const inspectorOpen = selectedHistory ? historyInspectorOpen : liveInspectorOpen
  const setInspectorOpen = selectedHistory ? setHistoryInspectorOpen : setLiveInspectorOpen
  let inspected: InspectedParams | null = stageImage
  if (generation.busy && !selectedHistory && generation.job) {
    const p = generation.job.params
    const fallbacks = { components: p.components ?? {}, loras: p.loras ?? [] }
    inspected = { ...p, ...fallbacks, seed: p.seed ?? '', sampler: p.sampler ?? '' }
  }
  if (mobilePanel === 'inspector' && !inspected) setMobilePanel('none')

  return (
    <div className="flex h-dvh w-screen flex-col overflow-hidden bg-background text-foreground desktop:flex-row">
      {isDesktop && navSidebar}

      <GenerationStage
        image={stageImage}
        isHistory={selectedHistory !== null}
        busy={generation.busy}
        job={generation.job}
        activeSummary={activeSummary}
        inspector={
          isDesktop &&
          inspected &&
          inspectorOpen && (
            <ParamsInspectorPanel
              params={inspected}
              recentlyApplied={recentlyApplied}
              applicableSampler={matchHistorySampler(inspected, activeArch)}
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
          a1111Prompt:
            activeArch?.defaults?.a1111_prompt == null
              ? null
              : (genParams.a1111_prompt ?? activeArch.defaults.a1111_prompt),
          onA1111PromptChange: (on) => setGenParams((p) => ({ ...p, a1111_prompt: on })),
          mode: promptMode,
          onModeChange: setPromptMode,
          showNegative,
          onShowNegativeChange: setShowNegative,
          busy: generation.busy,
          progress: generation.progress,
          statusText: generation.statusText,
          statusDetail: generation.statusDetail,
          error: generation.error,
          onDismissError: generation.dismissError,
          onGenerate: generate,
          disconnected: generation.disconnected,
          submitting: generation.submitting,
          cancelling: generation.cancelling,
          onCancel: generation.cancel,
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
            open={mobilePanel === 'inspector' && inspected !== null}
            onOpenChange={closeMobilePanel}
          >
            <SheetContent
              side="left"
              showCloseButton={false}
              aria-label={t('parameters')}
              className={`${MOBILE_SHEET_CLASS} max-w-[85vw] pl-[env(safe-area-inset-left)] data-[side=left]:w-80`}
            >
              {inspected && (
                <ParamsInspectorPanel
                  params={inspected}
                  recentlyApplied={recentlyApplied}
                  applicableSampler={matchHistorySampler(inspected, activeArch)}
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
                  name: stripSafetensorsExt(pendingArchSwitch.entry.name),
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
