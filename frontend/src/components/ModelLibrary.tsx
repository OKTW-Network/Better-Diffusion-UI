import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  ArrowLeft,
  Globe,
  ImageMinus,
  ImagePlus,
  ImageUp,
  Loader2,
  Plus,
  ScanSearch,
  Search,
  X,
} from 'lucide-react'
import { useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import {
  cancelDownload,
  deleteModelCover,
  getModelHeader,
  getModelLibrary,
  identifyModel,
  modelCoverUrl,
  setModelCover,
  updateModelMeta,
  type ModelDownload,
  type ModelEntry,
} from '@/api/client'
import { CivitaiBrowser } from '@/components/CivitaiBrowser'
import { CoverImage } from '@/components/CoverImage'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'
import { DOWNLOADS_KEY, entryKey, LIBRARY_KEY, type IdentifyAll } from '@/components/useModelLibrary'
import { formatBytes } from '@/i18n'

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
  downloads: ModelDownload[]
  identifyAll: IdentifyAll
  currentImageId: string | null
  onUse: (entry: ModelEntry) => void
  onInsertPrompt: (text: string) => void
}

export function ModelLibrary({ downloads, identifyAll, currentImageId, onUse, onInsertPrompt }: ModelLibraryProps) {
  const { t } = useTranslation()
  const qc = useQueryClient()
  const library = useQuery({ queryKey: LIBRARY_KEY, queryFn: getModelLibrary })
  const [filter, setFilter] = useState('')
  const [selectedKey, setSelectedKey] = useState<string | null>(null)
  const [browserOpen, setBrowserOpen] = useState(false)
  const { progress: identifying, error, notFound } = identifyAll

  const entries = library.data ?? []
  const selected = entries.find((e) => entryKey(e) === selectedKey) ?? null

  const replaceEntry = (next: ModelEntry) =>
    qc.setQueryData<ModelEntry[]>(LIBRARY_KEY, (list) =>
      list?.map((e) => (entryKey(e) === entryKey(next) ? next : e)),
    )

  const q = filter.trim().toLowerCase()
  const visible = q
    ? entries.filter((e) =>
        [e.name, e.meta.civitai?.model_name ?? '', ...(e.meta.trigger_words ?? [])].some((s) =>
          s.toLowerCase().includes(q),
        ),
      )
    : entries
  const groups = new Map<string, ModelEntry[]>()
  for (const e of visible) groups.set(e.folder, [...(groups.get(e.folder) ?? []), e])
  const shownDownloads = downloads.filter((d) => d.status !== 'done' && d.status !== 'cancelled')

  const browser = (
    <CivitaiBrowser
      open={browserOpen}
      onOpenChange={setBrowserOpen}
      library={entries}
      downloads={downloads}
    />
  )

  if (selected) {
    return (
      <>
        <ModelDetail
          key={selectedKey}
          entry={selected}
          currentImageId={currentImageId}
          onBack={() => setSelectedKey(null)}
          onChanged={replaceEntry}
          onUse={() => onUse(selected)}
          onInsertPrompt={onInsertPrompt}
        />
        {browser}
      </>
    )
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col">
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
          <Button type="button" variant="secondary" size="sm" onClick={() => setBrowserOpen(true)}>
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
        {[...groups].map(([folder, items]) => (
          <section key={folder} aria-label={folder} className="mb-2">
            <h3 className="px-1.5 pt-1 pb-1 font-mono text-[11px] text-muted-foreground">{folder}</h3>
            {items.map((e) => (
              <button
                key={e.name}
                type="button"
                onClick={() => setSelectedKey(entryKey(e))}
                className="flex w-full items-center gap-2 rounded-lg p-1.5 text-left hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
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
                    {e.meta.civitai ? `${e.meta.civitai.model_name} · ${e.meta.civitai.base_model}` : formatBytes(e.size)}
                  </span>
                </span>
              </button>
            ))}
          </section>
        ))}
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
  onBack,
  onChanged,
  onUse,
  onInsertPrompt,
}: {
  entry: ModelEntry
  currentImageId: string | null
  onBack: () => void
  onChanged: (e: ModelEntry) => void
  onUse: () => void
  onInsertPrompt: (text: string) => void
}) {
  const { t } = useTranslation()
  const fileInput = useRef<HTMLInputElement>(null)
  const triggerWords = entry.meta.trigger_words ?? []
  const savedNotes = entry.meta.notes ?? ''
  const [words, setWords] = useState(triggerWords.join(', '))
  const [weight, setWeight] = useState(entry.meta.preferred_weight?.toString() ?? '')
  const [notes, setNotes] = useState(savedNotes)
  const [notFound, setNotFound] = useState(false)
  const header = useQuery({ queryKey: ['model-header', entryKey(entry)], queryFn: () => getModelHeader(entry) })
  const isLora = entry.folder.endsWith('/lora')
  const c = entry.meta.civitai

  const action = useMutation({
    mutationFn: (fn: () => Promise<ModelEntry>) => fn(),
    onSuccess: onChanged,
  })
  const syncFields = (next: ModelEntry) => {
    setWords((next.meta.trigger_words ?? []).join(', '))
    setWeight(next.meta.preferred_weight?.toString() ?? '')
    setNotes(next.meta.notes ?? '')
  }
  const parsedWeight = weight.trim() === '' ? null : Number(weight)
  const dirty =
    words !== triggerWords.join(', ') ||
    notes !== savedNotes ||
    parsedWeight !== (entry.meta.preferred_weight ?? null)
  const save = () =>
    action.mutate(
      () =>
        updateModelMeta(entry, {
          trigger_words: words.split(',').map((w) => w.trim()).filter(Boolean),
          preferred_weight: parsedWeight !== null && Number.isFinite(parsedWeight) ? parsedWeight : null,
          notes,
        }),
      { onSuccess: syncFields },
    )

  const headerTags = (header.data?.tags ?? []).filter((tag) => !triggerWords.includes(tag))

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="flex items-center gap-1 border-b px-2 py-1.5">
        <Button type="button" variant="ghost" size="icon-sm" aria-label={t('back')} title={t('back')} onClick={onBack}>
          <ArrowLeft />
        </Button>
        <span className="min-w-0 flex-1 truncate text-xs font-medium" title={entry.name}>
          {stripExt(entry.name)}
        </span>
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
            disabled={!currentImageId || action.isPending}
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
            disabled={action.isPending}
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
            disabled={entry.cover == null || action.isPending}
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
            disabled={action.isPending}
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
        <Button type="button" size="sm" onClick={onUse}>
          <Plus />
          {isLora ? t('addToLoras') : t('useModel')}
        </Button>
        {action.isError && <p className="text-xs break-words text-destructive">{String(action.error)}</p>}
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
        {isLora && (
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
        )}
        <div className="grid gap-1.5">
          <Label htmlFor="model-notes" className="text-xs text-muted-foreground">
            {t('notes')}
          </Label>
          <Textarea id="model-notes" value={notes} onChange={(e) => setNotes(e.target.value)} />
        </div>
        {dirty && (
          <Button type="button" size="sm" disabled={action.isPending} onClick={save}>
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
    </div>
  )
}
