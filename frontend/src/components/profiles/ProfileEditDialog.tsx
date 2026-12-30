import { useMutation } from '@tanstack/react-query'
import { ChevronsDownUp, ChevronsUpDown, Loader2 } from 'lucide-react'
import { useId, useRef, useState, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import {
  replaceProfile,
  SAMPLING_OPTION_KEYS,
  type ArchitectureInfo,
  type HealthInfo,
  type ModelsCatalog,
  type Profile,
  type SamplingOptions,
  type SystemSettings,
} from '@/api/client'
import { ProfileGroupCard } from '@/components/profiles/ProfileGroupCard'
import { ProfileNameFields } from '@/components/profiles/ProfileNameFields'
import { BatchSection } from '@/components/settings/BatchSection'
import { CacheSection } from '@/components/settings/CacheSection'
import { DimensionsSection } from '@/components/settings/DimensionsSection'
import { LoraList, ModelSection } from '@/components/settings/ModelSection'
import { ProfileFieldContext } from '@/components/settings/profileFieldContext'
import { ProfileFieldSlot, ProfileSwitchField } from '@/components/settings/SettingsControls'
import { SamplingSection } from '@/components/settings/SamplingSection'
import { SystemSettingsFields } from '@/components/settings/SystemSettingsFields'
import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogError,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { Textarea } from '@/components/ui/textarea'
import {
  effectiveDefaults,
  resolveSamplerForArch,
  resolveScheduleForArch,
  setModelComponent,
  switchArchitecture,
  switchVariant,
  type GenerationSettings,
} from '@/lib/generation'
import {
  availableFieldsForArch,
  captureProfilePayload,
  draftArchIsKnown,
  GROUP_SPEC_BY_ID,
  groupCheckState,
  mergeProfileDraft,
  PROFILE_GROUPS,
  savedFieldsOf,
  toggleGroupSelection,
  type ProfileFieldKey,
  type ProfileGroupId,
} from '@/lib/profiles'

interface ProfileEditDialogProps {
  open: boolean
  onOpenChange: (open: boolean) => void
  profile: Profile | null
  changedElsewhere: boolean
  effectiveGenParams: GenerationSettings
  prompt: string
  negativePrompt: string
  systemSettings: SystemSettings
  catalog: ModelsCatalog | undefined
  deviceInfo: HealthInfo | undefined
  onSaved: (profile: Profile) => void
}

function EditDialogBody({
  profile,
  changedElsewhere,
  effectiveGenParams,
  prompt,
  negativePrompt,
  systemSettings,
  catalog,
  deviceInfo,
  onSaved,
  onClose,
  onPendingChange,
}: Omit<ProfileEditDialogProps, 'open' | 'onOpenChange' | 'profile'> & {
  profile: Profile
  onClose: () => void
  onPendingChange: (pending: boolean) => void
}) {
  const { t } = useTranslation()
  const id = useId()

  const [initial] = useState(() => mergeProfileDraft(profile, effectiveGenParams, systemSettings, catalog))
  const editedKeysRef = useRef(new Set<string>())
  const [modelEdited, setModelEdited] = useState(false)
  const [name, setName] = useState(profile.name)
  const [notes, setNotes] = useState(profile.notes)
  const [included, setIncluded] = useState<Set<ProfileFieldKey>>(() => savedFieldsOf(profile))
  const [genDraft, setGenDraft] = useState<GenerationSettings>(initial.gen)
  const [promptDraft, setPromptDraft] = useState(profile.generation.prompt ?? prompt)
  const [negDraft, setNegDraft] = useState(profile.generation.negative_prompt ?? negativePrompt)
  const [sysDraft, setSysDraft] = useState<SystemSettings>(initial.sys)
  const [lockedRatio, setLockedRatio] = useState<number | null>(null)
  const [expanded, setExpanded] = useState<Set<ProfileGroupId>>(() => {
    const saved = savedFieldsOf(profile)
    const open = new Set(PROFILE_GROUPS.filter((g) => g.fields.some((f) => saved.has(f.key))).map((g) => g.id))
    return open.size > 0 ? open : new Set<ProfileGroupId>(['model'])
  })

  const activeArch: ArchitectureInfo | undefined = catalog?.architectures.find(
    (a) => a.id === genDraft.architecture,
  )
  const archKnown = draftArchIsKnown(profile, included, modelEdited)
  const availableFields = availableFieldsForArch(activeArch, archKnown ? undefined : profile, genDraft.variant)
  const activeIncluded = new Set([...included].filter((k) => availableFields.has(k)))
  const defaults: SamplingOptions = effectiveDefaults(activeArch, genDraft.variant)

  const visibleGroups = PROFILE_GROUPS.filter((g) => g.fields.some((f) => availableFields.has(f.key)))
  const allExpanded = visibleGroups.length > 0 && visibleGroups.every((g) => expanded.has(g.id))

  const resolveDraftSampler = (
    p: GenerationSettings,
    next?: Partial<Pick<GenerationSettings, 'sampler' | 'prediction'>>,
  ): GenerationSettings => {
    const arch = catalog?.architectures.find((a) => a.id === p.architecture)
    const prediction = next && 'prediction' in next ? next.prediction : p.prediction
    const sampler =
      next && 'sampler' in next
        ? (next.sampler ?? null)
        : resolveSamplerForArch(p.sampler, arch, prediction, p.variant)
    return {
      ...p,
      ...(next && 'prediction' in next ? { prediction } : {}),
      sampler,
      scheduler: resolveScheduleForArch(sampler, p.scheduler, arch, prediction),
    }
  }

  const displayGen = archKnown ? resolveDraftSampler(genDraft) : genDraft

  const restoreSavedArchOptions = () => {
    setGenDraft((p) => {
      const saved = profile.generation as Record<string, unknown>
      const patch: Record<string, unknown> = {}
      for (const k of SAMPLING_OPTION_KEYS) {
        if (p[k] == null && saved[k] != null) {
          patch[k] = Array.isArray(saved[k]) ? [...saved[k]] : saved[k]
        }
      }
      if (saved.cache !== undefined && !editedKeysRef.current.has('cache')) patch.cache = saved.cache
      return Object.keys(patch).length > 0 ? { ...p, ...patch } : p
    })
  }

  const setGen = <K extends keyof GenerationSettings>(k: K, v: GenerationSettings[K]) => {
    editedKeysRef.current.add(k)
    if (k === 'sampler') {
      editedKeysRef.current.add('scheduler')
      setGenDraft((p) => resolveDraftSampler(p, { sampler: (v as GenerationSettings['sampler']) ?? null }))
      return
    }
    if (k === 'prediction' && archKnown) {
      editedKeysRef.current.add('sampler')
      editedKeysRef.current.add('scheduler')
      setGenDraft((p) => resolveDraftSampler(p, { prediction: v as GenerationSettings['prediction'] }))
      return
    }
    setGenDraft((p) => ({ ...p, [k]: v }))
  }
  const setSys = <K extends keyof SystemSettings>(k: K, v: SystemSettings[K]) => {
    editedKeysRef.current.add(k)
    setSysDraft((p) => ({ ...p, [k]: v }))
  }
  const editModel = (update: (p: GenerationSettings) => GenerationSettings) => {
    editedKeysRef.current.add('architecture')
    editedKeysRef.current.add('variant')
    editedKeysRef.current.add('components')
    setModelEdited(true)
    setGenDraft(update)
  }

  const toggleField = (field: ProfileFieldKey) => {
    const disablingBaseModel = field === 'base_model' && included.has('base_model')
    setIncluded((prev) => {
      const next = new Set(prev)
      if (next.has(field)) next.delete(field)
      else next.add(field)
      return next
    })
    if (disablingBaseModel) restoreSavedArchOptions()
  }

  const toggleGroup = (groupId: ProfileGroupId) => {
    const nextIncluded = toggleGroupSelection(groupId, included, availableFields)
    const disablingBaseModel =
      groupId === 'model' && included.has('base_model') && !nextIncluded.has('base_model')
    setIncluded(nextIncluded)
    if (disablingBaseModel) restoreSavedArchOptions()
  }

  const saveMutation = useMutation({
    mutationFn: () => {
      const payload = captureProfilePayload(
        activeIncluded,
        genDraft,
        promptDraft,
        negDraft,
        sysDraft,
        activeArch,
        {
          filterByArch: archKnown,
          preserveOmittedFrom: profile,
          editedKeys: editedKeysRef.current,
        },
      )
      return replaceProfile(profile.id, {
        name: name.trim(),
        notes: notes.trim(),
        generation: payload.generation,
        system: payload.system,
      })
    },
    onMutate: () => onPendingChange(true),
    onSettled: () => onPendingChange(false),
    onSuccess: (updated) => {
      onSaved(updated)
      onClose()
    },
  })

  const canSubmit = name.trim().length > 0 && !saveMutation.isPending

  const renderGroupContent = (groupId: ProfileGroupId): ReactNode => {
    switch (groupId) {
      case 'model':
        return (
          <ModelSection
            params={genDraft}
            activeArch={activeArch}
            catalog={catalog}
            onArchitectureChange={(arch) => editModel((p) => switchArchitecture(p, arch, activeArch, catalog))}
            onVariantChange={(v) => activeArch && editModel((p) => switchVariant(p, activeArch, v, catalog))}
            onComponentChange={(slotKey, value) => editModel((p) => setModelComponent(p, slotKey, value))}
            onChange={setGen}
            highlightedField={null}
          />
        )
      case 'lora':
        return (
          <ProfileFieldSlot field="loras">
            <LoraList
              id={`${id}-lora`}
              loras={genDraft.loras ?? []}
              files={activeArch ? (catalog?.files[activeArch.lora_folder] ?? []) : []}
              onChange={(next) => setGen('loras', next)}
            />
          </ProfileFieldSlot>
        )
      case 'prompt':
        return (
          <>
            <ProfileFieldSlot field="prompt">
              <Textarea
                aria-label={t('prompt')}
                value={promptDraft}
                onChange={(e) => {
                  editedKeysRef.current.add('prompt')
                  setPromptDraft(e.target.value)
                }}
                className="min-h-24"
              />
            </ProfileFieldSlot>
            <ProfileFieldSlot field="negative_prompt">
              <Textarea
                aria-label={t('negativePrompt')}
                value={negDraft}
                onChange={(e) => {
                  editedKeysRef.current.add('negative_prompt')
                  setNegDraft(e.target.value)
                }}
                className="min-h-20"
              />
            </ProfileFieldSlot>
            <ProfileSwitchField
              field="a1111_prompt"
              checked={genDraft.a1111_prompt ?? defaults.a1111_prompt ?? false}
              onCheckedChange={(checked) => setGen('a1111_prompt', checked)}
            />
          </>
        )
      case 'dimensions':
        return (
          <DimensionsSection
            params={genDraft}
            activeArch={activeArch}
            lockedRatio={lockedRatio}
            onLockedRatioChange={setLockedRatio}
            onSizeChange={(width, height) => {
              editedKeysRef.current.add('width')
              editedKeysRef.current.add('height')
              setGenDraft((p) => ({ ...p, width, height }))
            }}
            onChange={setGen}
            highlightedField={null}
          />
        )
      case 'sampling':
        return (
          <SamplingSection
            params={displayGen}
            activeArch={activeArch}
            onChange={setGen}
            highlightedField={null}
          />
        )
      case 'cache':
        return (
          <CacheSection
            params={genDraft}
            activeArch={activeArch}
            onChange={setGen}
            highlightedField={null}
          />
        )
      case 'batch':
        return (
          <BatchSection
            params={genDraft}
            onChange={setGen}
            highlightedField={null}
          />
        )
      case 'system':
        return (
          <SystemSettingsFields
            settings={sysDraft}
            onChange={setSys}
            deviceInfo={deviceInfo}
          />
        )
    }
  }

  return (
    <>
      <DialogHeader>
        <DialogTitle>{t('profileEditTitle')}</DialogTitle>
        <DialogDescription>{t('profileEditDesc')}</DialogDescription>
      </DialogHeader>

      <div className="thin-scrollbar flex min-h-0 flex-1 flex-col gap-3.5 overflow-y-auto px-5 py-4">
        <ProfileNameFields
          name={name}
          notes={notes}
          onNameChange={setName}
          onNotesChange={setNotes}
          onSubmit={() => canSubmit && saveMutation.mutate()}
        />

        <div className="flex items-center justify-between gap-2">
          <span className="text-xs font-medium text-muted-foreground">
            {t('profileSelectFields')}
          </span>
          <button
            type="button"
            onClick={() =>
              setExpanded(allExpanded ? new Set() : new Set(visibleGroups.map((g) => g.id)))
            }
            className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-medium text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
          >
            {allExpanded ? (
              <>
                <ChevronsDownUp className="size-3" />
                {t('profileCollapseAll')}
              </>
            ) : (
              <>
                <ChevronsUpDown className="size-3" />
                {t('profileExpandAll')}
              </>
            )}
          </button>
        </div>

        <ProfileFieldContext value={{ included: activeIncluded, available: availableFields, onToggle: toggleField }}>
          <div className="grid gap-2">
            {visibleGroups.map((group) => {
              const fields = group.fields.filter((f) => availableFields.has(f.key))
              const checkState = groupCheckState(group.id, activeIncluded, availableFields)
              const count = fields.filter((f) => activeIncluded.has(f.key)).length
              return (
                <ProfileGroupCard
                  key={group.id}
                  groupId={group.id}
                  label={t(GROUP_SPEC_BY_ID[group.id].labelKey)}
                  checkState={checkState}
                  selectedCount={count}
                  totalCount={fields.length}
                  open={expanded.has(group.id)}
                  onOpenChange={(open) => {
                    setExpanded((prev) => {
                      const next = new Set(prev)
                      if (open) next.add(group.id)
                      else next.delete(group.id)
                      return next
                    })
                  }}
                  onToggleGroup={() => toggleGroup(group.id)}
                >
                  {renderGroupContent(group.id)}
                </ProfileGroupCard>
              )
            })}
          </div>
        </ProfileFieldContext>
      </div>

      {changedElsewhere && !saveMutation.isPending && (
        <output className="mx-5 mb-3 shrink-0 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-[11px] text-amber-800 dark:text-amber-300">
          {t('profileChangedElsewhere')}
        </output>
      )}
      <DialogError>{saveMutation.isError ? String(saveMutation.error) : null}</DialogError>
      <DialogFooter>
        <span className="text-xs text-muted-foreground tabular-nums sm:mr-auto">
          {t('profileSelectedCount', { count: activeIncluded.size })}
        </span>
        <Button
          type="button"
          variant="outline"
          disabled={saveMutation.isPending}
          onClick={onClose}
        >
          {t('cancel')}
        </Button>
        <Button type="button" disabled={!canSubmit} onClick={() => saveMutation.mutate()}>
          {saveMutation.isPending && <Loader2 className="size-3.5 animate-spin" />}
          {t('save')}
        </Button>
      </DialogFooter>
    </>
  )
}

export function ProfileEditDialog(props: ProfileEditDialogProps) {
  const [isPending, setIsPending] = useState(false)
  return (
    <Dialog
      disablePointerDismissal
      open={props.open && props.profile !== null}
      onOpenChange={(next) => {
        if (!isPending) props.onOpenChange(next)
      }}
    >
      <DialogContent className="max-w-2xl" showCloseButton={!isPending}>
        {props.open && props.profile && (
          <EditDialogBody
            profile={props.profile}
            changedElsewhere={props.changedElsewhere}
            effectiveGenParams={props.effectiveGenParams}
            prompt={props.prompt}
            negativePrompt={props.negativePrompt}
            systemSettings={props.systemSettings}
            catalog={props.catalog}
            deviceInfo={props.deviceInfo}
            onSaved={props.onSaved}
            onClose={() => props.onOpenChange(false)}
            onPendingChange={setIsPending}
          />
        )}
      </DialogContent>
    </Dialog>
  )
}
