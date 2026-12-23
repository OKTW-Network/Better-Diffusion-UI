import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Check, Loader2 } from 'lucide-react'
import { lazy, Suspense, useCallback, useEffect, useState, useSyncExternalStore } from 'react'
import { useTranslation } from 'react-i18next'
import {
  deleteImage,
  getHealth,
  getImages,
  getModels,
  getSettings,
  updateSettings,
  type ArchitectureInfo,
  type GenerateParams,
  type ImageMeta,
  type ModelEntry,
  type ModelsCatalog,
  type Profile,
  type SystemSettings,
} from '@/api/client'
import { HEALTH_KEY, IMAGES_KEY, MODELS_KEY, SETTINGS_KEY } from '@/api/queryKeys'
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
import { useGenerationParams } from '@/hooks/useGenerationParams'
import { entryKey, useIdentifyAll } from '@/hooks/useModelActions'
import { useTimedFlag } from '@/hooks/useTimedFlag'
import { ignoresNegativePrompt, matchHistorySampler } from '@/lib/generation'
import { FIELD_SPEC_BY_KEY, type ProfileFieldKey } from '@/lib/profiles'
import { tidyPrompt, type PromptAssistSettings } from '@/lib/promptAssist'
import { loadSessionState, saveSessionState } from '@/lib/sessionState'
import { stripSafetensorsExt, type HighlightTarget } from '@/lib/utils'

const ModelLibrary = lazy(() =>
  import('@/components/ModelLibrary').then((m) => ({ default: m.ModelLibrary })),
)
const ProfilePanel = lazy(() =>
  import('@/components/profiles/ProfilePanel').then((m) => ({ default: m.ProfilePanel })),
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
  dimensions: 'size',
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
  const settingsQuery = useQuery({ queryKey: SETTINGS_KEY, queryFn: getSettings, staleTime: Infinity })
  const identifyAll = useIdentifyAll()

  useEffect(() => {
    if (health.error?.message.startsWith('401')) location.reload()
  }, [health.error])

  const isDesktop = useIsDesktop()
  const [initialSession] = useState(loadSessionState)
  const params = useGenerationParams(initialSession, catalog.data)
  const {
    prompt,
    negativePrompt,
    genParams,
    effectiveGenParams,
    activeArch,
    lockedRatio,
    showNegative,
    applyFields: editFields,
    applyModel: editModel,
    applySize: editSize,
    applyAll: editAll,
    applyProfile: editProfile,
    applyLibraryModel: editLibraryModel,
    forgetModel,
    insertIntoPrompt: insertPrompt,
    commitForSubmit,
  } = params
  const [activeImage, setActiveImage] = useState<ImageMeta | null>(null)
  const [selectedHistoryId, setSelectedHistoryId] = useState<string | null>(null)
  const [pendingDeleteId, setPendingDeleteId] = useState<string | null>(null)
  const [pendingArchSwitch, setPendingArchSwitch] = useState<{
    entry: ModelEntry
    targetArch: ArchitectureInfo
  } | null>(null)
  const [promptMode, setPromptMode] = useState<PromptMode>(initialSession.promptMode)
  const [applied, showApplied] = useTimedFlag<{
    key: string | null
    fields: ReadonlySet<string> | null
    modelKey: string | null
    profileId: string | null
  }>(1200)
  const recentlyApplied = applied?.key ?? null
  const highlightedField: HighlightTarget = applied?.fields ?? applied?.key ?? null
  const recentlyAppliedModel = applied?.modelKey ?? null
  const recentlyAppliedProfile = applied?.profileId ?? null
  const [darkMode, setDarkMode] = useState(() =>
    document.documentElement.classList.contains('dark'),
  )
  const [settingsTab, setSettingsTab] = useState<SettingsTab>(initialSession.settingsTab)
  const [mobilePanel, setMobilePanel] = useState<MobilePanel>('none')
  const [navSection, setNavSection] = useState<NavSection | null>('history')
  const [historyInspectorOpen, setHistoryInspectorOpen] = useState(true)
  const [liveInspectorOpen, setLiveInspectorOpen] = useState(false)
  const [mobileToast, showMobileToast] = useTimedFlag<string>(2000)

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
      if (document.querySelector('[role="dialog"][data-open], [role="alertdialog"][data-open]')) return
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

  function triggerFeedback(
    key: string,
    options?: { modelKey?: string; toastField?: string },
  ) {
    if (key !== 'prompt' && key !== 'negative_prompt') {
      setSettingsTab('generation')
    }
    showApplied({
      key,
      fields: null,
      modelKey: options?.modelKey ?? null,
      profileId: null,
    })
    if ((mobilePanel === 'inspector' || mobilePanel === 'menu') && key !== 'all') {
      const label = FIELD_LABELS[key as keyof typeof FIELD_LABELS]
      const field = options?.toastField ?? (label ? t(label) : key)
      showMobileToast(t('appliedField', { field }))
    }
  }

  function applyFields(patch: Partial<GenerateParams>, feedbackKey: string) {
    editFields(patch)
    triggerFeedback(feedbackKey)
  }

  function applyModel(m: InspectedParams) {
    if (editModel(m)) triggerFeedback('model')
  }

  function applySize(width: number, height: number) {
    editSize(width, height)
    triggerFeedback('dimensions')
  }

  function applyAll(m: InspectedParams) {
    editAll(m)
    triggerFeedback('all')
    if (mobilePanel === 'inspector') {
      setMobilePanel('none')
      setSelectedHistoryId(null)
      showMobileToast(t('allApplied'))
    }
  }

  async function applyProfile(
    profile: Profile,
    selectedFields: ReadonlySet<ProfileFieldKey>,
    nextSystem: SystemSettings | null,
    appliedFields: ReadonlySet<ProfileFieldKey>,
  ) {
    if (nextSystem !== null) {
      const prevDevice = settingsQuery.data?.device_index
      const saved = await updateSettings(nextSystem)
      qc.setQueryData(SETTINGS_KEY, saved)
      if (saved.device_index !== prevDevice) {
        void qc.invalidateQueries({ queryKey: HEALTH_KEY })
      }
    }
    editProfile(profile, selectedFields)
    const touchesSystem = nextSystem !== null
    const touchesGenSidebar = [...appliedFields].some((f) => {
      const spec = FIELD_SPEC_BY_KEY[f]
      return spec.section === 'generation' && spec.group !== 'prompt'
    })
    if (touchesSystem && !touchesGenSidebar) setSettingsTab('system')
    else if (touchesGenSidebar) setSettingsTab('generation')
    showApplied({
      key: null,
      fields: appliedFields.size > 0 ? appliedFields : null,
      modelKey: null,
      profileId: profile.id,
    })
    if (mobilePanel === 'menu') {
      setMobilePanel('none')
      showMobileToast(t('profileAppliedToast', { name: profile.name }))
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

    setSelectedHistoryId(null)
    void generation.submit(commitForSubmit(tidiedPrompt, tidiedNegative))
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
    editLibraryModel(e, arch)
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
    forgetModel(e)
  }

  function insertIntoPrompt(text: string) {
    insertPrompt(text)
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

  const profilesNode =
    navSection === 'profiles' ? (
      <Suspense fallback={<Loader2 className="mx-auto mt-6 size-4 animate-spin text-muted-foreground" />}>
        <ProfilePanel
          genParams={genParams}
          effectiveGenParams={effectiveGenParams}
          prompt={prompt}
          negativePrompt={negativePrompt}
          activeArch={activeArch}
          catalog={catalog.data}
          systemSettings={settingsQuery.data}
          deviceInfo={health.data}
          appliedProfileId={recentlyAppliedProfile}
          onApplyProfile={applyProfile}
        />
      </Suspense>
    ) : null

  const handleRefreshModels = () => void qc.invalidateQueries({ queryKey: MODELS_KEY })

  const navSidebar = (
    <NavSidebar
      section={navSection}
      onSectionChange={setNavSection}
      images={imageList}
      isLoading={images.isLoading}
      selectedId={selectedHistoryId}
      onDelete={handleDeleteImage}
      models={modelsNode}
      profiles={profilesNode}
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
      onChange={params.set}
      onSizeChange={params.setSize}
      lockedRatio={lockedRatio}
      onLockedRatioChange={params.setLockedRatio}
      catalog={catalog.data}
      onRefreshModels={handleRefreshModels}
      isRefreshingModels={catalog.isFetching}
      onArchitectureChange={params.changeArchitecture}
      onComponentChange={params.setComponent}
      deviceInfo={health.data}
      serverOffline={generation.connectionStatus === 'offline'}
      highlightedField={highlightedField}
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
          onPromptChange: params.setPrompt,
          onNegativePromptChange: params.setNegativePrompt,
          negativeOffReason: ignoresNegativePrompt(activeArch, genParams.cfg)
            ? t('negativeNoEffect', { cfg: genParams.cfg })
            : null,
          a1111Prompt:
            activeArch?.defaults?.a1111_prompt == null
              ? null
              : (genParams.a1111_prompt ?? activeArch.defaults.a1111_prompt),
          onA1111PromptChange: (on) => params.set('a1111_prompt', on),
          mode: promptMode,
          onModeChange: setPromptMode,
          showNegative,
          onShowNegativeChange: params.setShowNegative,
          busy: generation.busy,
          statusView: generation.statusView,
          error: generation.error,
          onDismissError: generation.dismissError,
          onGenerate: generate,
          disconnected: generation.disconnected,
          submitting: generation.submitting,
          cancelling: generation.cancelling,
          onCancel: generation.cancel,
          highlightField: highlightedField,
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
