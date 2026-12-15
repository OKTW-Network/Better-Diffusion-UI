import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  ArrowLeft,
  Check,
  ChevronDown,
  Globe,
  ImageMinus,
  ImagePlus,
  ImageUp,
  Loader2,
  Plus,
  ScanSearch,
  Search,
  Trash2,
  X,
} from 'lucide-react'
import { lazy, Suspense, useDeferredValue, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import {
  cancelDownload,
  deleteModel,
  deleteModelCover,
  getModelHeader,
  getModelLibrary,
  identifyModel,
  modelCoverUrl,
  setModelCover,
  updateModelMeta,
  type ArchitectureInfo,
  type ModelDownload,
  type ModelEntry,
} from '@/api/client'
import { replaceEntry } from '@/api/events'
const CivitaiBrowser = lazy(() =>
  import('@/components/CivitaiBrowser').then((m) => ({ default: m.CivitaiBrowser })),
)
import { CoverImage } from '@/components/CoverImage'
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
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'
import { DOWNLOADS_KEY, entryKey, LIBRARY_KEY, type IdentifyAll } from '@/components/useModelLibrary'
import { formatBytes } from '@/i18n'
import { cn } from '@/lib/utils'

const COLLAPSED_KEY = 'better-diffusion-ui:model-library-collapsed'

const stripExt = (name: string) => name.replace(/\.safetensors$/i, '')

/** A queued or running download, or one that failed (until dismissed). */
function DownloadRow({ d }: { d: ModelDownload }) {
  const { t } = useTranslation()
  const qc = useQueryClient()
  const active = d.status === 'queued' || d.status === 'running'
  const pct = d.total > 0 ? Math.min(100, (d.done / d.total) * 100) : 0
  const label = active ? t('cancelDownload') : t('remove')
  return (
    <div className="grid gap-1 rounded-lg border border-border/60 bg-background/60 px-2 py-1.5 text-xs">
      <div className="flex items-center gap-1.5">
        <span className="min-w-0 flex-1 truncate font-mono" title={d.name}>
          {stripExt(d.name)}
        </span>
        <Button
          type="button"
          variant="ghost"
          size="icon-xs"
          aria-label={label}
          title={label}
          onClick={() =>
            void cancelDownload(d.id)
              .catch(() => undefined)
              .then(() => qc.invalidateQueries({ queryKey: DOWNLOADS_KEY }))
          }
        >
          <X />
        </Button>
      </div>
      {active ? (
        <>
          <div className="h-1 overflow-hidden rounded-full bg-muted">
            <div className="h-full bg-primary transition-[width]" style={{ width: `${pct}%` }} />
          </div>
          <span className="text-muted-foreground tabular-nums">
            {d.status === 'queued' ? t('queued') : `${formatBytes(d.done)} / ${formatBytes(d.total)}`}
          </span>
        </>
      ) : (
        <span className="break-words text-destructive">{d.error}</span>
      )}
    </div>
  )
}

interface ModelLibraryProps {
  architectures: ArchitectureInfo[]
  downloads: ModelDownload[]
  identifyAll: IdentifyAll
  currentImageId: string | null
  appliedModelKey: string | null
  onUse: (entry: ModelEntry) => void
  onDeleted: (entry: ModelEntry) => void
  onInsertPrompt: (text: string) => void
}

export function ModelLibrary({
  architectures,
  downloads,
  identifyAll,
  currentImageId,
  appliedModelKey,
  onUse,
  onDeleted,
  onInsertPrompt,
}: ModelLibraryProps) {
  const { t } = useTranslation()
  const qc = useQueryClient()
  const library = useQuery({ queryKey: LIBRARY_KEY, queryFn: getModelLibrary })
  const [filter, setFilter] = useState('')
  const deferredFilter = useDeferredValue(filter)
  const [selectedKey, setSelectedKey] = useState<string | null>(null)
  const [browserOpen, setBrowserOpen] = useState(false)
  const [browserMounted, setBrowserMounted] = useState(false)
  const [collapsed, setCollapsed] = useState(() => (localStorage.getItem(COLLAPSED_KEY) ?? '').split(','))
  const { progress: identifying, error, notFound } = identifyAll

  const entries = library.data ?? []
  const selected = entries.find((e) => entryKey(e) === selectedKey) ?? null

  const updateEntry = (next: ModelEntry) =>
    qc.setQueryData<ModelEntry[]>(LIBRARY_KEY, (list) => replaceEntry(list, next))

  const q = deferredFilter.trim().toLowerCase()
  const visible = q
    ? entries.filter((e) =>
        [
          e.name,
          e.meta.civitai?.model_name ?? '',
          ...(e.meta.trigger_words ?? []),
          e.meta.default_prompt ?? '',
        ].some((s) => s.toLowerCase().includes(q)),
      )
    : entries
  const groups = new Map<string, Map<string, ModelEntry[]>>()
  for (const e of visible) {
    const [root] = e.folder.split('/')
    const folders = groups.get(root) ?? new Map<string, ModelEntry[]>()
    const list = folders.get(e.folder) ?? []
    list.push(e)
    groups.set(root, folders.set(e.folder, list))
  }
  const setGroupOpen = (root: string, open: boolean) => {
    const next = open ? collapsed.filter((r) => r !== root) : [...collapsed, root]
    setCollapsed(next)
    localStorage.setItem(COLLAPSED_KEY, next.join(','))
  }
  const shownDownloads = downloads.filter((d) => d.status !== 'done' && d.status !== 'cancelled')

  const browser = browserMounted ? (
    <Suspense fallback={null}>
      <CivitaiBrowser
        open={browserOpen}
        onOpenChange={setBrowserOpen}
        library={entries}
        downloads={downloads}
      />
    </Suspense>
  ) : null

  return (
    <div className={cn('relative flex min-h-0 flex-1 flex-col', selected && 'invisible')}>
      {selected && (
        <ModelDetail
          key={selectedKey}
          entry={selected}
          currentImageId={currentImageId}
          applied={appliedModelKey === selectedKey}
          onBack={() => setSelectedKey(null)}
          onChanged={updateEntry}
          onDeleted={() => {
            qc.setQueryData<ModelEntry[]>(LIBRARY_KEY, (list) =>
              list?.filter((e) => entryKey(e) !== selectedKey),
            )
            onDeleted(selected)
            void qc.invalidateQueries({ queryKey: ['models'] })
            void qc.invalidateQueries({ queryKey: LIBRARY_KEY })
            setSelectedKey(null)
          }}
          onUse={() => onUse(selected)}
          onInsertPrompt={onInsertPrompt}
        />
      )}
      <div className="grid gap-2 border-b p-3">
        <div className="relative">
          <Search className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted-foreground" />
          <Input
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder={t('filterModels')}
            aria-label={t('filterModels')}
            className="pl-8"
          />
        </div>
        <div className="grid grid-cols-2 gap-2">
          <Button
            type="button"
            variant="secondary"
            size="sm"
            onClick={() => {
              setBrowserMounted(true)
              setBrowserOpen(true)
            }}
          >
            <Globe />
            Civitai
          </Button>
          <Button
            type="button"
            variant="secondary"
            size="sm"
            disabled={identifying !== null}
            title={t('identifyAllHint')}
            onClick={() => void identifyAll.run(entries)}
          >
            {identifying ? <Loader2 className="animate-spin" /> : <ScanSearch />}
            {identifying ? `${identifying.done} / ${identifying.total}` : t('identifyAll')}
          </Button>
        </div>
        {error && <p className="text-xs break-words text-destructive">{error}</p>}
        {notFound > 0 && !identifying && (
          <p className="text-xs text-muted-foreground">{t('identifyNotFound', { count: notFound })}</p>
        )}
        {shownDownloads.map((d) => (
          <DownloadRow key={d.id} d={d} />
        ))}
      </div>

      <div className="thin-scrollbar min-h-0 flex-1 overflow-y-auto p-2">
        {library.isLoading && <Loader2 className="mx-auto mt-6 size-4 animate-spin text-muted-foreground" />}
        {library.isError && <p className="p-2 text-xs text-destructive">{String(library.error)}</p>}
        {library.isSuccess && visible.length === 0 && (
          <p className="px-2 py-6 text-center text-xs text-muted-foreground">
            {entries.length ? t('noMatchingModels') : t('noModelsYet')}
          </p>
        )}
        {[...groups].map(([root, folders]) => {
          const label = architectures.filter((a) => a.folder === root).map((a) => a.label).join(' / ') || root
          return (
            <Collapsible
              key={root}
              open={q !== '' || !collapsed.includes(root)}
              onOpenChange={(open) => setGroupOpen(root, open)}
              disabled={q !== ''}
              className="mb-1"
            >
              <h3>
                <CollapsibleTrigger className="group/arch flex w-full cursor-pointer items-center gap-1.5 rounded-lg p-1.5 text-left text-xs font-semibold outline-none hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring data-disabled:cursor-default data-disabled:hover:bg-transparent">
                  <ChevronDown className="size-3.5 shrink-0 -rotate-90 text-muted-foreground transition-transform group-data-panel-open/arch:rotate-0" />
                  <span className="min-w-0 flex-1 truncate" title={label}>
                    {label}
                  </span>
                  <span className="font-normal text-muted-foreground tabular-nums">
                    {[...folders.values()].reduce((n, items) => n + items.length, 0)}
                  </span>
                </CollapsibleTrigger>
              </h3>
              {/* -mx-2/px-2/pb-1 leave room for the focus ring the overflow clip would cut off */}
              <CollapsibleContent className="-mx-2 h-(--collapsible-panel-height) overflow-hidden px-2 transition-[height] duration-200 data-ending-style:h-0 data-starting-style:h-0">
                {[...folders].map(([folder, items]) => (
                  <section key={folder} aria-label={folder} className="pb-1">
                    <h4 className="px-1.5 py-1 font-mono text-[11px] text-muted-foreground" title={folder}>
                      {folder.slice(root.length + 1)}
                    </h4>
                    {items.map((e) => (
                      <button
                        key={e.name}
                        type="button"
                        onClick={() => setSelectedKey(entryKey(e))}
                        className="flex w-full items-center gap-2 rounded-lg p-1.5 text-left [content-visibility:auto] [contain-intrinsic-size:auto_52px] hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
                      >
                        <CoverImage
                          src={e.cover != null ? modelCoverUrl(e) : null}
                          nsfw={e.meta.cover_nsfw}
                          alt=""
                          className="size-10 shrink-0 rounded-md"
                        />
                        <span className="grid min-w-0 flex-1">
                          <span className="truncate text-xs font-medium" title={e.name}>
                            {stripExt(e.name)}
                          </span>
                          <span className="truncate text-[11px] text-muted-foreground">
                            {e.meta.civitai
                              ? `${e.meta.civitai.model_name} · ${e.meta.civitai.base_model}`
                              : formatBytes(e.size)}
                          </span>
                        </span>
                      </button>
                    ))}
                  </section>
                ))}
              </CollapsibleContent>
            </Collapsible>
          )
        })}
      </div>
      {browser}
    </div>
  )
}

function Chip({ text, onClick }: { text: string; onClick: () => void }) {
  const { t } = useTranslation()
  return (
    <button
      type="button"
      title={t('insertIntoPrompt')}
      onClick={onClick}
      className="max-w-full truncate rounded-md border border-border/80 bg-muted/50 px-1.5 py-0.5 font-mono text-[11px] hover:border-primary/60 hover:bg-primary/10"
    >
      {text}
    </button>
  )
}

function ModelDetail({
  entry,
  currentImageId,
  applied,
  onBack,
  onChanged,
  onDeleted,
  onUse,
  onInsertPrompt,
}: {
  entry: ModelEntry
  currentImageId: string | null
  applied: boolean
  onBack: () => void
  onChanged: (e: ModelEntry) => void
  onDeleted: () => void
  onUse: () => void
  onInsertPrompt: (text: string) => void
}) {
  const { t } = useTranslation()
  const fileInput = useRef<HTMLInputElement>(null)
  const isLora = entry.folder.endsWith('/lora')
  const triggerWords = entry.meta.trigger_words ?? []
  const savedFields = (meta: ModelEntry['meta']) => {
    const words = (meta.trigger_words ?? []).join(', ')
    return { words, defaultPrompt: meta.default_prompt || (!isLora ? words : ''), notes: meta.notes ?? '' }
  }
  const saved = savedFields(entry.meta)
  const [words, setWords] = useState(saved.words)
  const [defaultPrompt, setDefaultPrompt] = useState(saved.defaultPrompt)
  const [weight, setWeight] = useState(entry.meta.preferred_weight?.toString() ?? '')
  const [notes, setNotes] = useState(saved.notes)
  const [notFound, setNotFound] = useState(false)
  const [confirmDelete, setConfirmDelete] = useState(false)
  const header = useQuery({
    queryKey: ['model-header', entryKey(entry)],
    queryFn: () => getModelHeader(entry),
    staleTime: 5 * 60_000,
  })
  const c = entry.meta.civitai

  const action = useMutation({
    mutationFn: (fn: () => Promise<ModelEntry>) => fn(),
    onSuccess: onChanged,
  })
  const deleteMutation = useMutation({
    mutationFn: () => deleteModel(entry),
    onSuccess: onDeleted,
    onSettled: () => setConfirmDelete(false),
  })
  const syncFields = (next: ModelEntry) => {
    const s = savedFields(next.meta)
    setWords(s.words)
    setDefaultPrompt(s.defaultPrompt)
    setWeight(next.meta.preferred_weight?.toString() ?? '')
    setNotes(s.notes)
  }
  const parsedWeight = weight.trim() === '' ? null : Number(weight)
  const editedSince = (meta: ModelEntry['meta']) => {
    const s = savedFields(meta)
    return (
      (isLora
        ? words !== s.words || parsedWeight !== (meta.preferred_weight ?? null)
        : defaultPrompt !== s.defaultPrompt) || notes !== s.notes
    )
  }
  const dirty = editedSince(entry.meta)
  // another tab saved this model: take its values unless this form has unsaved edits
  const [shownMeta, setShownMeta] = useState(entry.meta)
  if (entry.meta !== shownMeta) {
    setShownMeta(entry.meta)
    if (!editedSince(shownMeta)) syncFields(entry)
  }
  const save = () =>
    action.mutate(
      () =>
        updateModelMeta(entry, {
          trigger_words: isLora ? words.split(',').map((w) => w.trim()).filter(Boolean) : [],
          default_prompt: isLora ? '' : defaultPrompt.trim(),
          preferred_weight: isLora && parsedWeight !== null && Number.isFinite(parsedWeight) ? parsedWeight : null,
          notes,
        }),
      { onSuccess: syncFields },
    )

  const triggerWordSet = isLora ? new Set(triggerWords) : null
  const headerTags = (header.data?.tags ?? []).filter((tag) => !triggerWordSet?.has(tag))
  const mutating = action.isPending || deleteMutation.isPending
  const mutationError = action.error ?? deleteMutation.error
  const useLabel = isLora ? t('addToLoras') : t('useModel')

  return (
    <div className="visible absolute inset-0 flex flex-col">
      <div className="flex items-center gap-1 border-b px-2 py-1.5">
        <Button type="button" variant="ghost" size="icon-sm" aria-label={t('back')} title={t('back')} onClick={onBack}>
          <ArrowLeft />
        </Button>
        <span className="min-w-0 flex-1 truncate text-xs font-medium" title={entry.name}>
          {stripExt(entry.name)}
        </span>
        <Button
          type="button"
          variant="ghost"
          size="icon-sm"
          aria-label={t('deleteModel')}
          title={t('deleteModel')}
          disabled={mutating}
          className="text-muted-foreground hover:text-destructive"
          onClick={() => setConfirmDelete(true)}
        >
          <Trash2 />
        </Button>
      </div>
      <div className="thin-scrollbar flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto p-3 *:shrink-0">
        <CoverImage
          src={entry.cover != null ? modelCoverUrl(entry) : null}
          nsfw={entry.meta.cover_nsfw}
          alt={stripExt(entry.name)}
          className="aspect-[3/4] w-full rounded-lg border border-border/60"
        />
        <div className="flex gap-1">
          <Button
            type="button"
            variant="secondary"
            size="icon-sm"
            aria-label={t('coverFromImage')}
            title={t('coverFromImage')}
            disabled={!currentImageId || mutating}
            onClick={() => currentImageId && action.mutate(() => setModelCover(entry, { imageId: currentImageId }))}
          >
            <ImagePlus />
          </Button>
          <Button
            type="button"
            variant="secondary"
            size="icon-sm"
            aria-label={t('uploadCover')}
            title={t('uploadCover')}
            disabled={mutating}
            onClick={() => fileInput.current?.click()}
          >
            <ImageUp />
          </Button>
          <Button
            type="button"
            variant="secondary"
            size="icon-sm"
            aria-label={t('removeCover')}
            title={t('removeCover')}
            disabled={entry.cover == null || mutating}
            onClick={() => action.mutate(() => deleteModelCover(entry))}
          >
            <ImageMinus />
          </Button>
          <input
            ref={fileInput}
            type="file"
            accept="image/*"
            hidden
            onChange={(e) => {
              const file = e.target.files?.[0]
              e.target.value = ''
              if (file) action.mutate(() => setModelCover(entry, { file }))
            }}
          />
          <Button
            type="button"
            variant="secondary"
            size="sm"
            className="ml-auto"
            disabled={mutating}
            title={t('identifyHint')}
            onClick={() =>
              action.mutate(
                async () => {
                  setNotFound(false)
                  const r = await identifyModel(entry)
                  setNotFound(!r.found)
                  return r.entry
                },
                { onSuccess: syncFields },
              )
            }
          >
            {action.isPending ? <Loader2 className="animate-spin" /> : <ScanSearch />}
            {t('identify')}
          </Button>
        </div>
        <Button
          type="button"
          variant={applied ? 'secondary' : 'default'}
          size="sm"
          className={cn(applied && 'border border-emerald-500/40 text-emerald-600 dark:text-emerald-400')}
          onClick={onUse}
        >
          {applied ? <Check /> : <Plus />}
          {applied ? t('applied') : useLabel}
        </Button>
        {mutationError && <p className="text-xs break-words text-destructive">{String(mutationError)}</p>}
        {notFound && <p className="text-xs text-muted-foreground">{t('notOnCivitai')}</p>}

        <dl className="grid grid-cols-[auto_1fr] gap-x-2 gap-y-1 text-xs">
          <dt className="text-muted-foreground">{t('folder')}</dt>
          <dd className="truncate font-mono">{entry.folder}</dd>
          <dt className="text-muted-foreground">{t('fileSize')}</dt>
          <dd className="tabular-nums">{formatBytes(entry.size)}</dd>
          {c && (
            <>
              <dt className="text-muted-foreground">Civitai</dt>
              <dd className="min-w-0">
                <a
                  href={`https://civitai.com/models/${c.model_id}?modelVersionId=${c.version_id}`}
                  target="_blank"
                  rel="noreferrer"
                  className="block truncate text-primary hover:underline"
                  title={`${c.model_name} · ${c.version_name}`}
                >
                  {c.model_name} · {c.version_name}
                </a>
              </dd>
              <dt className="text-muted-foreground">{t('baseModel')}</dt>
              <dd>{c.base_model}</dd>
            </>
          )}
        </dl>

        {isLora ? (
          <>
            {triggerWords.length > 0 && (
              <div className="flex flex-wrap gap-1">
                {triggerWords.map((w) => (
                  <Chip key={w} text={w} onClick={() => onInsertPrompt(w)} />
                ))}
              </div>
            )}

            <div className="grid gap-1.5">
              <Label htmlFor="model-trigger-words" className="text-xs text-muted-foreground">
                {t('triggerWords')}
              </Label>
              <Input
                id="model-trigger-words"
                value={words}
                onChange={(e) => setWords(e.target.value)}
                placeholder={t('triggerWordsPlaceholder')}
                className="font-mono"
              />
            </div>
            <div className="grid gap-1.5">
              <Label htmlFor="model-weight" className="text-xs text-muted-foreground">
                {t('preferredWeight')}
              </Label>
              <Input
                id="model-weight"
                type="number"
                step={0.05}
                min={-4}
                max={4}
                value={weight}
                onChange={(e) => setWeight(e.target.value)}
                placeholder="1"
              />
            </div>
          </>
        ) : (
          <div className="grid gap-1.5">
            <div className="flex items-center justify-between gap-2">
              <Label htmlFor="model-default-prompt" className="text-xs text-muted-foreground">
                {t('defaultPrompt')}
              </Label>
              {defaultPrompt.trim() && (
                <Button
                  type="button"
                  variant="ghost"
                  size="xs"
                  onClick={() => onInsertPrompt(defaultPrompt.trim())}
                >
                  <Plus className="size-3" />
                  {t('insertIntoPrompt')}
                </Button>
              )}
            </div>
            <Textarea
              id="model-default-prompt"
              value={defaultPrompt}
              onChange={(e) => setDefaultPrompt(e.target.value)}
              placeholder={t('defaultPromptPlaceholder')}
            />
          </div>
        )}
        <div className="grid gap-1.5">
          <Label htmlFor="model-notes" className="text-xs text-muted-foreground">
            {t('notes')}
          </Label>
          <Textarea id="model-notes" value={notes} onChange={(e) => setNotes(e.target.value)} />
        </div>
        {dirty && (
          <Button type="button" size="sm" disabled={mutating} onClick={save}>
            {t('save')}
          </Button>
        )}

        {headerTags.length > 0 && (
          <div className="grid gap-1.5">
            <p className="text-xs text-muted-foreground">{t('trainingTags')}</p>
            <div className="flex flex-wrap gap-1">
              {headerTags.map((w) => (
                <Chip key={w} text={w} onClick={() => onInsertPrompt(w)} />
              ))}
            </div>
          </div>
        )}
      </div>

      <AlertDialog
        open={confirmDelete}
        onOpenChange={(open) => {
          if (!open && !deleteMutation.isPending) setConfirmDelete(false)
        }}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>{t('deleteModelTitle')}</AlertDialogTitle>
            <AlertDialogDescription>{t('deleteModelDesc', { name: entry.name })}</AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel disabled={deleteMutation.isPending}>{t('cancel')}</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              disabled={deleteMutation.isPending}
              onClick={() => deleteMutation.mutate()}
            >
              {deleteMutation.isPending ? t('deleting') : t('delete')}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  )
}
