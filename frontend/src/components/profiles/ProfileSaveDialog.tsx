import { useMutation } from '@tanstack/react-query'
import { Loader2 } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import {
  createProfile,
  patchProfile,
  type ArchitectureInfo,
  type ModelsCatalog,
  type Profile,
  type SystemSettings,
} from '@/api/client'
import { ProfileFieldTree } from '@/components/profiles/ProfileFieldTree'
import { ProfileNameFields } from '@/components/profiles/ProfileNameFields'
import { formatProfileFieldValue } from '@/components/profiles/format'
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
import type { GenerationSettings } from '@/lib/generation'
import {
  availableFieldsForArch,
  captureProfilePayload,
  readProfileField,
  savedFieldsOf,
  toggleGroupSelection,
  type ProfileFieldKey,
  type ProfileGroupId,
} from '@/lib/profiles'

type SaveDialogProps = {
  open: boolean
  onOpenChange: (open: boolean) => void
  mode: 'create' | 'patch'
  target?: Profile | null
  effectiveGenParams: GenerationSettings
  prompt: string
  negativePrompt: string
  systemSettings: SystemSettings
  activeArch: ArchitectureInfo | undefined
  catalog: ModelsCatalog | undefined
  onSaved: (profile: Profile) => void
}

function PresetButton({ label, onClick }: { label: string; onClick: () => void }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="rounded px-1.5 py-0.5 text-[11px] font-medium text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
    >
      {label}
    </button>
  )
}

function SaveDialogBody({
  mode,
  target,
  effectiveGenParams,
  prompt,
  negativePrompt,
  systemSettings,
  activeArch,
  catalog,
  onSaved,
  onClose,
  onPendingChange,
}: Omit<SaveDialogProps, 'open' | 'onOpenChange'> & {
  onClose: () => void
  onPendingChange: (pending: boolean) => void
}) {
  const { t } = useTranslation()
  const isPatch = mode === 'patch' && target != null

  const availableFields = availableFieldsForArch(activeArch, undefined, effectiveGenParams.variant)
  const targetSaved = target ? savedFieldsOf(target) : null

  const [name, setName] = useState('')
  const [notes, setNotes] = useState('')
  const [selected, setSelected] = useState<Set<ProfileFieldKey>>(() => new Set<ProfileFieldKey>())

  const currentPayload = captureProfilePayload(
    availableFields,
    effectiveGenParams,
    prompt,
    negativePrompt,
    systemSettings,
    activeArch,
  )

  const saveMutation = useMutation({
    mutationFn: async () => {
      const payload = captureProfilePayload(
        selected,
        effectiveGenParams,
        prompt,
        negativePrompt,
        systemSettings,
        activeArch,
      )
      if (isPatch) {
        return patchProfile(target.id, {
          ...(Object.keys(payload.generation).length > 0 ? { generation: payload.generation } : {}),
          ...(Object.keys(payload.system).length > 0 ? { system: payload.system } : {}),
        })
      }
      return createProfile({
        name: name.trim(),
        notes: notes.trim(),
        generation: payload.generation,
        system: payload.system,
      })
    },
    onMutate: () => onPendingChange(true),
    onSettled: () => onPendingChange(false),
    onSuccess: (saved) => {
      onSaved(saved)
      onClose()
    },
  })

  const toggleField = (field: ProfileFieldKey) => {
    setSelected((prev) => {
      const next = new Set(prev)
      if (next.has(field)) next.delete(field)
      else next.add(field)
      return next
    })
  }

  const toggleGroup = (groupId: ProfileGroupId) => {
    setSelected((prev) => toggleGroupSelection(groupId, prev, availableFields))
  }

  const canSubmit = selected.size > 0 && (isPatch || name.trim().length > 0) && !saveMutation.isPending

  return (
    <>
      <DialogHeader>
        <DialogTitle>
          {isPatch ? t('profileUpdateTitle', { name: target.name }) : t('profileSaveNewTitle')}
        </DialogTitle>
        <DialogDescription>
          {isPatch ? t('profileUpdateDesc') : t('profileSaveNewDesc')}
        </DialogDescription>
      </DialogHeader>

      <div className="thin-scrollbar flex min-h-0 flex-1 flex-col gap-3.5 overflow-y-auto px-5 py-4">
        {!isPatch && (
          <ProfileNameFields
            name={name}
            notes={notes}
            onNameChange={setName}
            onNotesChange={setNotes}
            onSubmit={() => canSubmit && saveMutation.mutate()}
          />
        )}

        <div className="grid gap-1.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-medium text-muted-foreground">
              {t('profileSelectFields')}
            </span>
            <div className="flex items-center gap-0.5">
              {isPatch && targetSaved && (
                <PresetButton
                  label={t('profileBadgeSaved')}
                  onClick={() =>
                    setSelected(new Set([...targetSaved].filter((k) => availableFields.has(k))))
                  }
                />
              )}
              <PresetButton
                label={t('profileSelectAll')}
                onClick={() => setSelected(new Set(availableFields))}
              />
              <PresetButton
                label={t('profileClearSelection')}
                onClick={() => setSelected(new Set())}
              />
            </div>
          </div>

          <ProfileFieldTree
            availableFields={availableFields}
            selectedFields={selected}
            onToggleField={toggleField}
            onToggleGroup={toggleGroup}
            renderPreview={(field) =>
              formatProfileFieldValue(
                field,
                readProfileField(field, currentPayload.generation, currentPayload.system),
                t,
                catalog,
              )
            }
            renderBadge={
              isPatch && targetSaved
                ? (field) => (
                    <span
                      className={
                        targetSaved.has(field)
                          ? 'rounded-full border border-border/60 bg-muted px-1.5 py-0.5 text-[10px] leading-none font-medium text-muted-foreground'
                          : 'rounded-full border border-primary/25 bg-primary/10 px-1.5 py-0.5 text-[10px] leading-none font-medium text-primary'
                      }
                    >
                      {targetSaved.has(field) ? t('profileBadgeSaved') : t('profileBadgeAdd')}
                    </span>
                  )
                : undefined
            }
          />
        </div>

        {selected.size === 0 && (
          <p className="text-[11px] text-muted-foreground">{t('profileSelectAtLeastOne')}</p>
        )}
      </div>

      <DialogError>{saveMutation.isError ? String(saveMutation.error) : null}</DialogError>
      <DialogFooter>
        <span className="text-xs text-muted-foreground tabular-nums sm:mr-auto">
          {t('profileSelectedCount', { count: selected.size })}
        </span>
        <Button
          type="button"
          variant="outline"
          disabled={saveMutation.isPending}
          onClick={onClose}
        >
          {t('cancel')}
        </Button>
        <Button
          type="button"
          disabled={!canSubmit}
          onClick={() => saveMutation.mutate()}
        >
          {saveMutation.isPending && <Loader2 className="size-3.5 animate-spin" />}
          {isPatch ? t('profileConfirmUpdate') : t('save')}
        </Button>
      </DialogFooter>
    </>
  )
}

export function ProfileSaveDialog(props: SaveDialogProps) {
  const [isPending, setIsPending] = useState(false)
  return (
    <Dialog
      disablePointerDismissal
      open={props.open}
      onOpenChange={(next) => {
        if (!isPending) props.onOpenChange(next)
      }}
    >
      <DialogContent className="max-w-lg" showCloseButton={!isPending}>
        {props.open && (
          <SaveDialogBody
            mode={props.mode}
            target={props.target}
            effectiveGenParams={props.effectiveGenParams}
            prompt={props.prompt}
            negativePrompt={props.negativePrompt}
            systemSettings={props.systemSettings}
            activeArch={props.activeArch}
            catalog={props.catalog}
            onSaved={props.onSaved}
            onClose={() => props.onOpenChange(false)}
            onPendingChange={setIsPending}
          />
        )}
      </DialogContent>
    </Dialog>
  )
}
