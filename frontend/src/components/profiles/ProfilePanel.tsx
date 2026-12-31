import { useQuery, useQueryClient } from '@tanstack/react-query'
import {
  AlertTriangle,
  ArrowRightToLine,
  Bookmark,
  Check,
  Loader2,
  Plus,
  Search,
  X,
} from 'lucide-react'
import { useDeferredValue, useRef, useState } from 'react'
import { flushSync } from 'react-dom'
import { useTranslation } from 'react-i18next'
import {
  getProfiles,
  type ArchitectureInfo,
  type HealthInfo,
  type ModelsCatalog,
  type Profile,
  type SystemSettings,
} from '@/api/client'
import { PROFILES_KEY } from '@/api/queryKeys'
import { ProfileApplyDialog } from '@/components/profiles/ProfileApplyDialog'
import { ProfileDetail } from '@/components/profiles/ProfileDetail'
import { ProfileEditDialog } from '@/components/profiles/ProfileEditDialog'
import { ProfileSaveDialog } from '@/components/profiles/ProfileSaveDialog'
import {
  formatArchLabel,
  formatProfileSummary,
  profileHasMissingFiles,
  profileMatchesQuery,
} from '@/components/profiles/format'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import type { GenerationSettings } from '@/lib/generation'
import {
  GROUP_SPEC_BY_ID,
  sameValue,
  savedFieldsOf,
  savedGroupsOf,
  type ProfileFieldKey,
} from '@/lib/profiles'
import { cn } from '@/lib/utils'

interface ProfilePanelProps {
  genParams: GenerationSettings
  effectiveGenParams: GenerationSettings
  prompt: string
  negativePrompt: string
  activeArch: ArchitectureInfo | undefined
  catalog: ModelsCatalog | undefined
  systemSettings: SystemSettings | undefined
  deviceInfo: HealthInfo | undefined
  appliedProfileId: string | null
  onApplyProfile: (
    profile: Profile,
    selectedFields: ReadonlySet<ProfileFieldKey>,
    nextSystem: SystemSettings | null,
    appliedFields: ReadonlySet<ProfileFieldKey>,
  ) => Promise<void>
}

const compareCodePoint = (a: string, b: string) => {
  if (a < b) return -1
  if (a > b) return 1
  return 0
}

function sortProfiles(list: Profile[]) {
  return list.toSorted(
    (a, b) =>
      compareCodePoint(a.name.toLowerCase(), b.name.toLowerCase()) ||
      compareCodePoint(a.id, b.id),
  )
}

export function ProfilePanel({
  genParams,
  effectiveGenParams,
  prompt,
  negativePrompt,
  activeArch,
  catalog,
  systemSettings,
  deviceInfo,
  appliedProfileId,
  onApplyProfile,
}: ProfilePanelProps) {
  const { t } = useTranslation()
  const qc = useQueryClient()
  const profilesQuery = useQuery({ queryKey: PROFILES_KEY, queryFn: getProfiles })

  const listRef = useRef<HTMLDivElement>(null)
  const [filter, setFilter] = useState('')
  const deferredFilter = useDeferredValue(filter)
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [saveDialog, setSaveDialog] = useState<{ mode: 'create' | 'patch'; target: Profile | null } | null>(null)
  const [editingProfile, setEditingProfile] = useState<Profile | null>(null)
  const [applyTarget, setApplyTarget] = useState<{
    profile: Profile
    fields: Set<ProfileFieldKey>
  } | null>(null)
  const [applying, setApplying] = useState(false)
  const [applyError, setApplyError] = useState<string | null>(null)

  const profiles = profilesQuery.data ?? []
  const selected = profiles.find((p) => p.id === selectedId) ?? null
  const editingChangedElsewhere =
    editingProfile !== null &&
    !sameValue(editingProfile, profiles.find((p) => p.id === editingProfile.id))
  const visible = deferredFilter.trim()
    ? profiles.filter((p) => profileMatchesQuery(p, deferredFilter, catalog))
    : profiles

  const replaceCache = (oldId: string, next: Profile) => {
    const prev = qc.getQueryData<Profile[]>(PROFILES_KEY)
    if (!prev) {
      void qc.invalidateQueries({ queryKey: PROFILES_KEY })
    } else {
      const rest = prev.filter((p) => p.id !== oldId && p.id !== next.id)
      qc.setQueryData<Profile[]>(PROFILES_KEY, sortProfiles([...rest, next]))
    }
    if (selectedId === oldId && next.id !== oldId) setSelectedId(next.id)
  }

  const removeCache = (id: string) => {
    qc.setQueryData<Profile[]>(PROFILES_KEY, (prev) => prev?.filter((p) => p.id !== id))
  }

  const closeDetail = () => {
    flushSync(() => setSelectedId(null))
    listRef.current?.focus()
  }

  const requestApply = (profile: Profile, fields: ReadonlySet<ProfileFieldKey>) => {
    setApplyError(null)
    setApplyTarget({ profile, fields: new Set(fields) })
  }

  const confirmApply = (
    nextSystem: SystemSettings | null,
    appliedFields: ReadonlySet<ProfileFieldKey>,
  ) => {
    if (!applyTarget || applying) return
    setApplying(true)
    setApplyError(null)
    void onApplyProfile(applyTarget.profile, applyTarget.fields, nextSystem, appliedFields).then(
      () => {
        setApplyTarget(null)
        setApplying(false)
        return undefined
      },
      (err: unknown) => {
        setApplyError(String(err))
        setApplying(false)
      },
    )
  }

  const actionsDisabled = !systemSettings || !catalog

  let listBody = null
  if (profilesQuery.isLoading) {
    listBody = (
      <div className="flex flex-1 items-start justify-center p-6">
        <Loader2 className="size-4 animate-spin text-muted-foreground" />
      </div>
    )
  } else if (profilesQuery.isSuccess && visible.length === 0) {
    listBody = (
      <div className="thin-scrollbar flex min-h-0 flex-1 flex-col overflow-y-auto p-4 text-center">
        <div className="my-auto flex w-full flex-col items-center gap-3 rounded-2xl border border-dashed border-border/80 bg-muted/20 px-4 py-8">
          <div className="flex size-11 items-center justify-center rounded-full bg-muted text-muted-foreground">
            <Bookmark className="size-5" aria-hidden="true" />
          </div>
          <div className="grid gap-1">
            <p className="text-sm font-medium">
              {profiles.length === 0 ? t('profileEmptyTitle') : t('noMatchingProfiles')}
            </p>
            <p className="text-xs leading-relaxed text-muted-foreground">
              {profiles.length === 0 ? t('profileEmptyHint') : t('profileNoSearchMatchHint')}
            </p>
          </div>
          {profiles.length === 0 && (
            <Button
              type="button"
              variant="outline"
              size="sm"
              disabled={actionsDisabled}
              onClick={() => setSaveDialog({ mode: 'create', target: null })}
            >
              <Plus className="size-3.5" />
              {t('profileSaveCurrent')}
            </Button>
          )}
        </div>
      </div>
    )
  } else {
    listBody = (
      <div className="thin-scrollbar flex min-h-0 flex-1 flex-col gap-2 overflow-y-auto p-2.5">
        {visible.map((p) => {
          const groups = savedGroupsOf(p)
          const savedCount = savedFieldsOf(p).size
          const isApplied = appliedProfileId === p.id
          const summary = formatProfileSummary(p, t)
          const hasMissing = profileHasMissingFiles(p, catalog)
          return (
            <div
              key={p.id}
              className={cn(
                'group relative rounded-xl border bg-background/70 transition-colors',
                isApplied
                  ? 'border-emerald-500/45 bg-emerald-500/[0.05]'
                  : 'border-border/70 hover:border-foreground/20 hover:bg-muted/35',
              )}
            >
              <button
                type="button"
                onClick={() => setSelectedId(p.id)}
                className="grid w-full min-w-0 flex-1 gap-1 rounded-xl p-2.5 pr-12 text-left outline-none focus-visible:ring-2 focus-visible:ring-ring"
              >
                <div className="flex min-w-0 items-center gap-1.5">
                  <span className="min-w-0 truncate text-xs font-semibold text-foreground">
                    {p.name}
                  </span>
                  {p.generation.architecture && (
                    <span className="shrink-0 rounded bg-primary/10 px-1.5 py-0.5 text-[10px] leading-none font-medium text-primary">
                      {formatArchLabel(p.generation.architecture, catalog, p.generation.variant)}
                    </span>
                  )}
                  {hasMissing && (
                    <AlertTriangle
                      className="size-3 shrink-0 text-destructive"
                      aria-label={t('profileMissingShort')}
                    />
                  )}
                </div>
                {summary && (
                  <div className="truncate font-mono text-[11px] text-muted-foreground" title={summary}>
                    {summary}
                  </div>
                )}
                {p.notes && (
                  <div className="truncate text-[11px] text-muted-foreground/80">
                    {p.notes}
                  </div>
                )}
                <div className="mt-0.5 flex flex-wrap gap-1">
                  {groups.map((g) => (
                    <span
                      key={g}
                      className={cn(
                        'rounded border px-1.5 py-0.5 text-[10px] leading-none',
                        g === 'system'
                          ? 'border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-300'
                          : 'border-border/50 bg-muted/40 text-muted-foreground',
                      )}
                    >
                      {t(GROUP_SPEC_BY_ID[g].labelKey)}
                    </span>
                  ))}
                </div>
              </button>
              <Button
                type="button"
                variant={isApplied ? 'secondary' : 'outline'}
                size="icon-sm"
                aria-label={t('profileQuickApply', { name: p.name })}
                title={t('profileQuickApply', { name: p.name })}
                disabled={actionsDisabled || savedCount === 0}
                className={cn(
                  'absolute top-2.5 right-2.5 size-7.5 transition-colors',
                  isApplied
                    ? 'border-emerald-500/40 text-emerald-600 dark:text-emerald-400'
                    : 'hover:border-primary hover:bg-primary hover:text-primary-foreground dark:hover:border-primary dark:hover:bg-primary',
                )}
                onClick={() => requestApply(p, savedFieldsOf(p))}
              >
                {isApplied ? <Check className="size-3.5" /> : <ArrowRightToLine className="size-3.5" />}
              </Button>
            </div>
          )
        })}
      </div>
    )
  }

  return (
    <div className="relative flex min-h-0 flex-1 flex-col">
      <div
        ref={listRef}
        tabIndex={-1}
        aria-hidden={selected ? true : undefined}
        className={cn(
          'flex min-h-0 flex-1 flex-col outline-none',
          selected && 'invisible pointer-events-none [&_*]:transition-none!',
        )}
      >
        <div className="grid gap-2 border-b p-3">
          <div className="relative">
            <Search className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted-foreground" />
            <Input
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
              placeholder={t('profileSearch')}
              aria-label={t('profileSearch')}
              className={cn('pl-8', filter && 'pr-7')}
            />
            {filter && (
              <button
                type="button"
                aria-label={t('profileClearSearch')}
                title={t('profileClearSearch')}
                onClick={() => setFilter('')}
                className="absolute top-1/2 right-1.5 flex size-5 -translate-y-1/2 items-center justify-center rounded text-muted-foreground hover:bg-muted hover:text-foreground"
              >
                <X className="size-3" />
              </button>
            )}
          </div>
          <Button
            type="button"
            variant="secondary"
            size="sm"
            disabled={actionsDisabled}
            onClick={() => setSaveDialog({ mode: 'create', target: null })}
          >
            <Plus className="size-3.5" />
            {t('profileSaveCurrent')}
          </Button>
        </div>

        {profilesQuery.isError && (
          <p
            role="alert"
            className="m-3 rounded-lg border border-destructive/30 bg-destructive/10 px-3 py-2 text-[11px] break-words text-destructive"
          >
            {String(profilesQuery.error)}
          </p>
        )}

        {listBody}
      </div>

      {selected && (
        <ProfileDetail
          key={selected.id}
          profile={selected}
          catalog={catalog}
          applied={appliedProfileId === selected.id}
          actionsDisabled={actionsDisabled}
          onBack={closeDetail}
          onRequestApply={requestApply}
          onEdit={(p) => setEditingProfile(p)}
          onUpdateFromCurrent={(p) => setSaveDialog({ mode: 'patch', target: p })}
          onDuplicated={(dup) => {
            replaceCache(dup.id, dup)
            setSelectedId(dup.id)
          }}
          onDeleted={(id) => {
            removeCache(id)
            closeDetail()
          }}
        />
      )}

      {systemSettings && catalog && (
        <>
          <ProfileSaveDialog
            open={saveDialog !== null}
            onOpenChange={(open) => {
              if (!open) setSaveDialog(null)
            }}
            mode={saveDialog?.mode ?? 'create'}
            target={saveDialog?.target ?? null}
            effectiveGenParams={effectiveGenParams}
            prompt={prompt}
            negativePrompt={negativePrompt}
            systemSettings={systemSettings}
            activeArch={activeArch}
            catalog={catalog}
            onSaved={(saved) => {
              replaceCache(saved.id, saved)
              setSelectedId(saved.id)
            }}
          />

          <ProfileEditDialog
            open={editingProfile !== null}
            onOpenChange={(open) => {
              if (!open) setEditingProfile(null)
            }}
            profile={editingProfile}
            changedElsewhere={editingChangedElsewhere}
            effectiveGenParams={effectiveGenParams}
            prompt={prompt}
            negativePrompt={negativePrompt}
            systemSettings={systemSettings}
            catalog={catalog}
            deviceInfo={deviceInfo}
            onSaved={(updated) => {
              replaceCache(editingProfile?.id ?? updated.id, updated)
            }}
          />

          <ProfileApplyDialog
            open={applyTarget !== null}
            onOpenChange={(open) => {
              if (!open) {
                setApplyTarget(null)
                setApplyError(null)
              }
            }}
            profile={applyTarget?.profile ?? null}
            selectedFields={applyTarget?.fields ?? new Set()}
            genParams={genParams}
            prompt={prompt}
            negativePrompt={negativePrompt}
            systemSettings={systemSettings}
            catalog={catalog}
            deviceInfo={deviceInfo}
            isPending={applying}
            error={applyError}
            onConfirm={confirmApply}
          />
        </>
      )}
    </div>
  )
}
