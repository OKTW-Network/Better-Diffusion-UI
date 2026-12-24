import { useMutation } from '@tanstack/react-query'
import {
  ArrowLeft,
  ArrowRightToLine,
  Check,
  Copy,
  Pencil,
  RefreshCw,
  Trash2,
} from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import {
  createProfile,
  deleteProfile,
  type ModelsCatalog,
  type Profile,
} from '@/api/client'
import { ProfileFieldTree } from '@/components/profiles/ProfileFieldTree'
import { formatProfileFieldValue } from '@/components/profiles/format'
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
import {
  PROFILE_GROUPS,
  missingFilesForField,
  readProfileField,
  savedFieldsOf,
  toggleGroupSelection,
  type ProfileFieldKey,
  type ProfileGroupId,
} from '@/lib/profiles'
import { cn } from '@/lib/utils'

const ALL_GROUP_IDS = PROFILE_GROUPS.map((g) => g.id)

interface ProfileDetailProps {
  profile: Profile
  catalog: ModelsCatalog | undefined
  applied: boolean
  actionsDisabled: boolean
  onBack: () => void
  onRequestApply: (profile: Profile, selected: ReadonlySet<ProfileFieldKey>) => void
  onEdit: (profile: Profile) => void
  onUpdateFromCurrent: (profile: Profile) => void
  onDuplicated: (profile: Profile) => void
  onDeleted: (id: string) => void
}

export function ProfileDetail({
  profile,
  catalog,
  applied,
  actionsDisabled,
  onBack,
  onRequestApply,
  onEdit,
  onUpdateFromCurrent,
  onDuplicated,
  onDeleted,
}: ProfileDetailProps) {
  const { t } = useTranslation()
  const savedFields = savedFieldsOf(profile)
  const [excluded, setExcluded] = useState<Set<ProfileFieldKey>>(() => new Set())
  const [confirmDelete, setConfirmDelete] = useState(false)

  // Newly added fields default to checked; only fields explicitly unchecked stay excluded
  const activeSelected = new Set([...savedFields].filter((k) => !excluded.has(k)))

  const duplicateMutation = useMutation({
    mutationFn: () =>
      createProfile({
        name: [...t('profileCopyName', { name: profile.name })].slice(0, 120).join(''),
        notes: profile.notes,
        generation: profile.generation,
        system: profile.system,
      }),
    onSuccess: onDuplicated,
  })

  const deleteMutation = useMutation({
    mutationFn: () => deleteProfile(profile.id),
    onSuccess: () => onDeleted(profile.id),
    onSettled: () => setConfirmDelete(false),
  })

  const mutating = duplicateMutation.isPending || deleteMutation.isPending
  const error = duplicateMutation.error ?? deleteMutation.error

  const toggleField = (field: ProfileFieldKey) => {
    setExcluded((prev) => {
      const next = new Set(prev)
      if (next.has(field)) next.delete(field)
      else next.add(field)
      return next
    })
  }

  const toggleGroup = (groupId: ProfileGroupId) => {
    const nextSelected = toggleGroupSelection(groupId, activeSelected, savedFields)
    setExcluded(new Set([...savedFields].filter((k) => !nextSelected.has(k))))
  }

  const allSelected = savedFields.size > 0 && activeSelected.size === savedFields.size

  return (
    <div className="absolute inset-0 flex flex-col">
      <div className="flex shrink-0 items-center gap-1 border-b px-2 py-1.5">
        <Button
          type="button"
          variant="ghost"
          size="icon-sm"
          aria-label={t('back')}
          title={t('back')}
          onClick={onBack}
        >
          <ArrowLeft />
        </Button>
        <span className="min-w-0 flex-1 truncate text-xs font-semibold" title={profile.name}>
          {profile.name}
        </span>
        <Button
          type="button"
          variant="ghost"
          size="icon-sm"
          aria-label={t('profileDelete')}
          title={t('profileDelete')}
          disabled={mutating}
          className="text-muted-foreground hover:text-destructive"
          onClick={() => setConfirmDelete(true)}
        >
          <Trash2 />
        </Button>
      </div>

      <div className="thin-scrollbar flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto p-3 *:shrink-0">
        <div className="grid grid-cols-3 gap-1.5">
          <Button
            type="button"
            variant="outline"
            size="sm"
            className="h-8 gap-1 px-2 text-xs"
            disabled={actionsDisabled || mutating}
            onClick={() => onEdit(profile)}
            title={t('profileEdit')}
          >
            <Pencil className="size-3" />
            <span className="truncate">{t('profileEdit')}</span>
          </Button>
          <Button
            type="button"
            variant="outline"
            size="sm"
            className="h-8 gap-1 px-2 text-xs"
            disabled={actionsDisabled || mutating}
            onClick={() => onUpdateFromCurrent(profile)}
            title={t('profileUpdateFromCurrent')}
          >
            <RefreshCw className="size-3" />
            <span className="truncate">{t('profileUpdateShort')}</span>
          </Button>
          <Button
            type="button"
            variant="outline"
            size="sm"
            className="h-8 gap-1 px-2 text-xs"
            disabled={mutating}
            onClick={() => {
              deleteMutation.reset()
              duplicateMutation.mutate()
            }}
            title={t('profileDuplicate')}
          >
            <Copy className="size-3" />
            <span className="truncate">{t('profileDuplicate')}</span>
          </Button>
        </div>

        {profile.notes && (
          <p className="rounded-r-md border-l-2 border-primary/30 bg-muted/30 px-2.5 py-2 text-xs leading-relaxed break-words whitespace-pre-wrap text-muted-foreground">
            {profile.notes}
          </p>
        )}

        {error && (
          <p
            role="alert"
            className="rounded-lg border border-destructive/30 bg-destructive/10 px-2.5 py-1.5 text-[11px] break-words text-destructive"
          >
            {String(error)}
          </p>
        )}

        {savedFields.size === 0 ? (
          <div className="flex flex-col items-center gap-3 rounded-xl border border-dashed border-border/80 bg-muted/20 px-4 py-6 text-center">
            <p className="text-xs text-muted-foreground">{t('profileEmptyFields')}</p>
            <div className="flex flex-wrap justify-center gap-1.5">
              <Button
                type="button"
                variant="outline"
                size="sm"
                disabled={actionsDisabled || mutating}
                onClick={() => onEdit(profile)}
              >
                <Pencil className="size-3" />
                {t('profileEdit')}
              </Button>
              <Button
                type="button"
                variant="secondary"
                size="sm"
                disabled={actionsDisabled || mutating}
                onClick={() => onUpdateFromCurrent(profile)}
              >
                <RefreshCw className="size-3" />
                {t('profileUpdateFromCurrent')}
              </Button>
            </div>
          </div>
        ) : (
          <div className="grid gap-1.5">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5">
                <span className="text-[11px] font-medium text-muted-foreground">
                  {t('profileSavedFields')}
                </span>
                <span className="rounded-full bg-muted px-1.5 py-0.5 text-[10px] font-medium text-muted-foreground tabular-nums">
                  {activeSelected.size}/{savedFields.size}
                </span>
              </div>
              <button
                type="button"
                className="text-[11px] font-medium text-primary hover:underline"
                onClick={() => setExcluded(allSelected ? new Set(savedFields) : new Set())}
              >
                {allSelected ? t('profileDeselectAll') : t('profileSelectAll')}
              </button>
            </div>

            <ProfileFieldTree
              availableFields={savedFields}
              selectedFields={activeSelected}
              onToggleField={toggleField}
              onToggleGroup={toggleGroup}
              defaultExpandedGroups={ALL_GROUP_IDS}
              renderPreview={(field) =>
                formatProfileFieldValue(
                  field,
                  readProfileField(field, profile.generation, profile.system),
                  t,
                  catalog,
                )
              }
              renderBadge={(field) => {
                if (field !== 'base_model' && field !== 'loras') return null
                const missing = missingFilesForField(
                  field,
                  profile.generation.architecture ?? undefined,
                  profile.generation.components ?? undefined,
                  profile.generation.loras ?? undefined,
                  catalog,
                )
                if (missing.length === 0) return null
                return (
                  <span
                    title={t('profileMissingFiles', { files: missing.join(', ') })}
                    className="shrink-0 rounded-full border border-destructive/30 bg-destructive/10 px-1.5 py-0.5 text-[10px] leading-none font-medium text-destructive"
                  >
                    {t('profileMissingShort')}
                  </span>
                )
              }}
            />
          </div>
        )}
      </div>

      <div className="shrink-0 border-t bg-card/80 p-3">
        <Button
          type="button"
          variant={applied ? 'secondary' : 'default'}
          size="sm"
          className={cn(
            'h-9 w-full gap-1.5 desktop:h-8',
            applied && 'border border-emerald-500/40 text-emerald-600 dark:text-emerald-400',
          )}
          disabled={actionsDisabled || activeSelected.size === 0 || mutating}
          onClick={() => onRequestApply(profile, activeSelected)}
        >
          {applied ? (
            <>
              <Check className="size-3.5 text-emerald-500" />
              {t('applied')}
            </>
          ) : (
            <>
              <ArrowRightToLine className="size-3.5" />
              {allSelected
                ? t('profileApplyAll')
                : t('profileApplySelected', {
                    selected: activeSelected.size,
                    total: savedFields.size,
                  })}
            </>
          )}
        </Button>
      </div>

      <AlertDialog
        open={confirmDelete}
        onOpenChange={(open) => {
          if (!open && !deleteMutation.isPending) setConfirmDelete(false)
        }}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>{t('profileDeleteTitle')}</AlertDialogTitle>
            <AlertDialogDescription>
              {t('profileDeleteDesc', { name: profile.name })}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel disabled={deleteMutation.isPending}>
              {t('cancel')}
            </AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              disabled={deleteMutation.isPending}
              onClick={() => {
                duplicateMutation.reset()
                deleteMutation.mutate()
              }}
            >
              {deleteMutation.isPending ? t('deleting') : t('delete')}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  )
}
