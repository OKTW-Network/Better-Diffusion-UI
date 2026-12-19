import { useQuery, useQueryClient } from '@tanstack/react-query'
import { ChevronDown, Globe, Loader2, ScanSearch, Search, X } from 'lucide-react'
import { lazy, Suspense, useDeferredValue, useState } from 'react'
import { useTranslation } from 'react-i18next'
import {
  cancelDownload,
  getModelLibrary,
  modelCoverUrl,
  type ArchitectureInfo,
  type ModelDownload,
  type ModelEntry,
} from '@/api/client'
import { replaceEntry } from '@/api/events'
import { DOWNLOADS_KEY, LIBRARY_KEY, MODELS_KEY } from '@/api/queryKeys'
import { CoverImage } from '@/components/CoverImage'
import { ModelDetail } from '@/components/ModelDetail'
import { Button } from '@/components/ui/button'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible'
import { Input } from '@/components/ui/input'
import { entryKey, useDownloads, type IdentifyAll } from '@/hooks/useModelActions'
import { cn, formatBytes, stripSafetensorsExt } from '@/lib/utils'

const CivitaiBrowser = lazy(() =>
  import('@/components/CivitaiBrowser').then((m) => ({ default: m.CivitaiBrowser })),
)

const COLLAPSED_KEY = 'better-diffusion-ui:model-library-collapsed'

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
          {stripSafetensorsExt(d.name)}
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
  identifyAll: IdentifyAll
  currentImageId: string | null
  appliedModelKey: string | null
  onUse: (entry: ModelEntry) => void
  onDeleted: (entry: ModelEntry) => void
  onInsertPrompt: (text: string) => void
}

export function ModelLibrary({
  architectures,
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
  const downloads = useDownloads()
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
            void qc.invalidateQueries({ queryKey: MODELS_KEY })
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
                      // contain-intrinsic-size is content-box (excludes p-1.5), so match CoverImage's size-10
                      <button
                        key={e.name}
                        type="button"
                        onClick={() => setSelectedKey(entryKey(e))}
                        className="flex w-full items-center gap-2 rounded-lg p-1.5 text-left [content-visibility:auto] [contain-intrinsic-size:auto_2.5rem] hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
                      >
                        <CoverImage
                          src={e.cover != null ? modelCoverUrl(e) : null}
                          nsfw={e.meta.cover_nsfw}
                          alt=""
                          className="size-10 shrink-0 rounded-md"
                        />
                        <span className="grid min-w-0 flex-1">
                          <span className="truncate text-xs font-medium" title={e.name}>
                            {stripSafetensorsExt(e.name)}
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
