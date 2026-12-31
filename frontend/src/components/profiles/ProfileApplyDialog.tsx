import { AlertTriangle, ArrowRight, Info, Loader2 } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import type { HealthInfo, ModelsCatalog, Profile, SystemSettings } from '@/api/client'
import { formatProfileFieldValue } from '@/components/profiles/format'
import { MONO_PREVIEW_FIELDS, PROFILE_GROUP_ICONS } from '@/components/profiles/groupMeta'
import { ProfileApplyVramCard } from '@/components/profiles/ProfileApplyVramCard'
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
  computeProfileDiff,
  FIELD_SPEC_BY_KEY,
  GROUP_SPEC_BY_ID,
  PROFILE_GROUPS,
  type ProfileFieldKey,
} from '@/lib/profiles'
import { cn } from '@/lib/utils'
import { hasMemoryAffectingChanges, pickGpu } from '@/lib/vram'

interface ProfileApplyDialogProps {
  open: boolean
  onOpenChange: (open: boolean) => void
  title?: string
  profile: Pick<Profile, 'name' | 'generation' | 'system'> | null
  selectedFields: ReadonlySet<ProfileFieldKey>
  genParams: GenerationSettings
  prompt: string
  negativePrompt: string
  systemSettings: SystemSettings
  catalog: ModelsCatalog | undefined
  deviceInfo: HealthInfo | undefined
  isPending: boolean
  error: string | null
  onConfirm: (nextSystem: SystemSettings | null, appliedFields: ReadonlySet<ProfileFieldKey>) => void
}

export function ProfileApplyDialog({
  open,
  onOpenChange,
  title,
  profile,
  selectedFields,
  genParams,
  prompt,
  negativePrompt,
  systemSettings,
  catalog,
  deviceInfo,
  isPending,
  error,
  onConfirm,
}: ProfileApplyDialogProps) {
  const { t } = useTranslation()

  const diff = profile
    ? computeProfileDiff(
        { genParams, prompt, negativePrompt, system: systemSettings },
        profile,
        selectedFields,
        catalog,
      )
    : null
  const grouped = PROFILE_GROUPS.map((group) => ({
    group,
    entries: (diff?.entries ?? []).filter((e) => e.category === group.id),
  })).filter((g) => g.entries.length > 0)

  const hasChanges = (diff?.entries.length ?? 0) > 0
  const hasSystemChanges = grouped.some((g) => g.group.id === 'system')
  const beforeGpu =
    deviceInfo?.gpus.find((g) => g.index === deviceInfo.device_index) ??
    pickGpu(systemSettings.device_index, deviceInfo?.gpus)
  const afterGpu = diff?.nextSystem ? pickGpu(diff.nextSystem.device_index, deviceInfo?.gpus) : beforeGpu
  const showVramPreview =
    open && diff !== null && hasChanges && hasMemoryAffectingChanges(diff.entries) && afterGpu !== undefined
  const unsupportedLabels = (diff?.unsupportedFields ?? []).map((k) =>
    t(k === 'scheduler' ? 'scheduleType' : FIELD_SPEC_BY_KEY[k].labelKey),
  )
  const allUnsupported = !hasChanges && diff !== null && diff.unchangedCount === 0 && unsupportedLabels.length > 0
  const unsupportedNotice = unsupportedLabels.length > 0 && (
    <div className="flex items-start gap-2 rounded-lg border border-border/70 bg-muted/40 px-3 py-2 text-[11px] text-muted-foreground">
      <Info className="mt-0.5 size-3.5 shrink-0" />
      <span>{t('profileUnsupportedIgnored', { fields: unsupportedLabels.join(', ') })}</span>
    </div>
  )

  return (
    <Dialog
      open={open && profile !== null}
      onOpenChange={(next) => {
        if (!isPending) onOpenChange(next)
      }}
    >
      {/* The diff is already gone while closing, so skip the exit animation */}
      <DialogContent
        className="max-w-xl data-closed:animate-none data-closed:opacity-0"
        showCloseButton={!isPending}
      >
        <DialogHeader>
          <DialogTitle>{title ?? t('profileApplyTitle', { name: profile?.name ?? '' })}</DialogTitle>
          <DialogDescription>{t('profileApplyDesc')}</DialogDescription>
        </DialogHeader>

        <div className="thin-scrollbar flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto px-5 py-4">
          {!hasChanges ? (
            <>
              <p className="rounded-lg border border-dashed border-border/80 bg-muted/20 px-4 py-6 text-center text-xs text-muted-foreground">
                {allUnsupported
                  ? t('profileAllUnsupported', { fields: unsupportedLabels.join(', ') })
                  : t('profileNoChanges')}
              </p>
              {!allUnsupported && unsupportedNotice}
            </>
          ) : (
            <>
              {showVramPreview && (
                <ProfileApplyVramCard
                  beforeParams={diff.beforeGenParams}
                  afterParams={diff.afterGenParams}
                  beforeSystem={systemSettings}
                  nextSystem={diff.nextSystem}
                  beforeTotal={beforeGpu?.memory ?? 0}
                  afterTotal={afterGpu.memory}
                />
              )}
              {unsupportedNotice}
              {hasSystemChanges && (
                <div className="flex items-start gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-[11px] text-amber-800 dark:text-amber-300">
                  <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
                  <span>{t('profileGlobalSystemNote')}</span>
                </div>
              )}

              {grouped.map(({ group, entries }) => {
                const GroupIcon = PROFILE_GROUP_ICONS[group.id]
                const isSystem = group.id === 'system'
                return (
                  <section
                    key={group.id}
                    className={cn(
                      'grid gap-2 rounded-lg border bg-background/60 p-3',
                      isSystem ? 'border-amber-500/35' : 'border-border/70',
                    )}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <h3 className="flex items-center gap-1.5 text-[11px] font-semibold tracking-wider text-muted-foreground uppercase">
                        <GroupIcon
                          className={cn(
                            'size-3.5 shrink-0',
                            isSystem && 'text-amber-600 dark:text-amber-400',
                          )}
                          aria-hidden="true"
                        />
                        {t(GROUP_SPEC_BY_ID[group.id].labelKey)}
                      </h3>
                      <span
                        className={cn(
                          'rounded-full px-1.5 py-0.5 text-[10px] font-medium tabular-nums',
                          isSystem
                            ? 'bg-amber-500/15 text-amber-700 dark:text-amber-300'
                            : 'bg-muted text-muted-foreground',
                        )}
                      >
                        {entries.length}
                      </span>
                    </div>

                    <div className="grid gap-1.5">
                      {entries.map((entry) => {
                        const beforeText = formatProfileFieldValue(entry.field, entry.before, t, catalog)
                        const afterText = formatProfileFieldValue(entry.field, entry.after, t, catalog)
                        const isPromptField =
                          entry.field === 'prompt' || entry.field === 'negative_prompt'
                        const isMono = MONO_PREVIEW_FIELDS.has(entry.field)
                        const beforePrompt =
                          typeof entry.before === 'string' && entry.before.trim()
                            ? entry.before
                            : t('noneParen')
                        const afterPrompt =
                          typeof entry.after === 'string' && entry.after.trim()
                            ? entry.after
                            : t('noneParen')
                        return (
                          <div
                            key={entry.field}
                            className="grid gap-1.5 rounded-md border border-border/50 bg-muted/20 px-2.5 py-2 text-xs"
                          >
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span className="font-medium">
                                {t(FIELD_SPEC_BY_KEY[entry.field].labelKey)}
                              </span>
                              {entry.reason === 'reset' && (
                                <span className="rounded-full bg-muted px-1.5 py-0.5 text-[10px] leading-none font-medium text-muted-foreground">
                                  {t('profileSideEffect')}
                                </span>
                              )}
                            </div>

                            {isPromptField ? (
                              <div className="grid gap-1.5 text-[11px]">
                                <del className="thin-scrollbar max-h-28 overflow-y-auto border-l-2 border-muted-foreground/30 pl-2 break-words whitespace-pre-wrap text-muted-foreground line-through decoration-muted-foreground/50">
                                  {beforePrompt}
                                </del>
                                <ins className="thin-scrollbar max-h-28 overflow-y-auto border-l-2 border-primary/60 pl-2 break-words whitespace-pre-wrap font-medium text-foreground no-underline">
                                  {afterPrompt}
                                </ins>
                              </div>
                            ) : (
                              <div className="flex min-w-0 flex-wrap items-center gap-1.5 text-[11px]">
                                <del
                                  className={cn(
                                    'max-w-full rounded bg-muted/75 px-1.5 py-0.5 break-words text-muted-foreground line-through decoration-muted-foreground/50',
                                    isMono && 'font-mono',
                                  )}
                                >
                                  {beforeText}
                                </del>
                                <ArrowRight className="size-3 shrink-0 text-muted-foreground/70" />
                                <ins
                                  className={cn(
                                    'max-w-full rounded px-1.5 py-0.5 break-words font-medium text-foreground no-underline ring-1',
                                    isSystem
                                      ? 'bg-amber-500/12 ring-amber-500/25'
                                      : 'bg-primary/10 ring-primary/15',
                                    isMono && 'font-mono',
                                  )}
                                >
                                  {afterText}
                                </ins>
                              </div>
                            )}

                            {entry.missingFiles && entry.missingFiles.length > 0 && (
                              <p className="flex items-start gap-1 text-[11px] text-destructive">
                                <AlertTriangle className="mt-0.5 size-3 shrink-0" />
                                <span className="break-all">
                                  {t('profileMissingFiles', { files: entry.missingFiles.join(', ') })}
                                </span>
                              </p>
                            )}
                          </div>
                        )
                      })}
                    </div>
                  </section>
                )
              })}
            </>
          )}
        </div>

        <DialogError>{error}</DialogError>
        <DialogFooter>
          {diff && hasChanges && (
            <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[11px] text-muted-foreground tabular-nums sm:mr-auto">
              <span className="font-medium text-foreground">
                {t('profileChangesCount', { count: diff.entries.length })}
              </span>
              {diff.unchangedCount > 0 && (
                <span>{t('profileUnchangedCount', { count: diff.unchangedCount })}</span>
              )}
            </div>
          )}
          <Button
            type="button"
            variant="outline"
            disabled={isPending}
            onClick={() => onOpenChange(false)}
          >
            {t('cancel')}
          </Button>
          <Button
            type="button"
            disabled={!hasChanges || isPending}
            onClick={() => {
              const appliedFields = new Set(
                (diff?.entries ?? []).filter((e) => e.reason === 'profile').map((e) => e.field),
              )
              onConfirm(diff?.nextSystem ?? null, appliedFields)
            }}
          >
            {isPending && <Loader2 className="size-3.5 animate-spin" />}
            {t('profileConfirmApply')}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
