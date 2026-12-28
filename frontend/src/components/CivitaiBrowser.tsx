import { useInfiniteQuery, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { ArrowLeft, Check, Download, ExternalLink, KeyRound, Loader2, Search } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import {
  getCivitaiStatus,
  searchCivitai,
  setCivitaiKey,
  startDownload,
  type CivitaiModel,
  type CivitaiQuery,
  type ModelDownload,
  type ModelEntry,
} from '@/api/client'
import { CIVITAI_STATUS_KEY, DOWNLOADS_KEY, civitaiSearchKey } from '@/api/queryKeys'
import { CoverImage } from '@/components/CoverImage'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Sheet, SheetContent, SheetTitle } from '@/components/ui/sheet'
import { Switch } from '@/components/ui/switch'
import { entryKey, useDownloads } from '@/hooks/useModelActions'
import { cn, formatBytes } from '@/lib/utils'

const SFW_MAX_LEVEL = 2
const NSFW_KEY = 'better-diffusion-ui:civitai-nsfw'
const SORTS = [
  { value: 'Hot', label: 'sortHot' },
  { value: 'Highest Rated', label: 'sortHighestRated' },
  { value: 'Most Downloaded', label: 'sortMostDownloaded' },
  { value: 'Newest', label: 'sortNewest' },
] as const
const PERIODS = [
  { value: 'AllTime', label: 'periodAllTime' },
  { value: 'Year', label: 'periodYear' },
  { value: 'Month', label: 'periodMonth' },
  { value: 'Week', label: 'periodWeek' },
  { value: 'Day', label: 'periodDay' },
] as const

function FilterSelect({
  label,
  value,
  items,
  onChange,
}: {
  label: string
  value: string
  items: { value: string; label: string }[]
  onChange: (v: string) => void
}) {
  return (
    <Select value={value} items={items} onValueChange={(v) => onChange(v ?? '')}>
      <SelectTrigger aria-label={label} className="w-auto min-w-32">
        <span className="text-muted-foreground">{label}</span>
        <SelectValue className="text-foreground" />
      </SelectTrigger>
      <SelectContent>
        {items.map((item) => (
          <SelectItem key={item.value} value={item.value}>
            {item.label}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  )
}

interface CivitaiBrowserProps {
  open: boolean
  onOpenChange: (open: boolean) => void
  library: ModelEntry[]
}

export function CivitaiBrowser({ open, onOpenChange, library }: CivitaiBrowserProps) {
  const { t } = useTranslation()
  const qc = useQueryClient()
  const [includeNsfw, setIncludeNsfw] = useState(() => localStorage.getItem(NSFW_KEY) === '1')
  const status = useQuery({
    queryKey: CIVITAI_STATUS_KEY,
    queryFn: getCivitaiStatus,
    enabled: open,
    staleTime: 60_000,
  })
  const [text, setText] = useState('')
  const [type, setType] = useState('')
  const [baseModel, setBaseModel] = useState('')
  const [sort, setSort] = useState<string>(SORTS[0].value)
  const [period, setPeriod] = useState<string>(PERIODS[0].value)
  const [submitted, setSubmitted] = useState('')
  const [selected, setSelected] = useState<CivitaiModel | null>(null)
  const [keyInput, setKeyInput] = useState('')

  const q: CivitaiQuery = {
    query: submitted,
    types: type ? [type] : [],
    baseModels: baseModel ? [baseModel] : [],
    sort,
    period,
    nsfw: includeNsfw,
  }
  const results = useInfiniteQuery({
    queryKey: civitaiSearchKey(q),
    queryFn: ({ pageParam }) => searchCivitai(q, pageParam),
    initialPageParam: null as string | null,
    getNextPageParam: (last) => last.next_cursor ?? undefined,
    enabled: open,
    staleTime: 5 * 60_000,
  })
  const keyMutation = useMutation({
    mutationFn: setCivitaiKey,
    onSuccess: (s) => {
      qc.setQueryData(CIVITAI_STATUS_KEY, s)
      setKeyInput('')
    },
  })

  const items = results.data?.pages.flatMap((p) => p.items) ?? []
  const all = t('all')

  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent
        side="left"
        className="gap-0 bg-background p-0 pl-[env(safe-area-inset-left)] data-[side=left]:w-[min(64rem,100vw)] data-[side=left]:sm:max-w-none"
      >
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-b px-4 py-3 pr-12">
          <SheetTitle className="text-base">Civitai</SheetTitle>
          <div className="flex h-8 items-center gap-2 text-xs">
            <Switch
              id="civitai-nsfw"
              checked={includeNsfw}
              onCheckedChange={(v) => {
                localStorage.setItem(NSFW_KEY, v ? '1' : '0')
                setIncludeNsfw(v)
              }}
            />
            <Label htmlFor="civitai-nsfw" className="text-xs">
              {t('includeNsfw')}
            </Label>
          </div>
          {status.data &&
            (status.data.has_key ? (
              <div className="flex h-8 items-center gap-1.5 text-xs text-muted-foreground">
                <KeyRound className="size-3.5" />
                {t('apiKeySet')}
                <Button
                  type="button"
                  variant="ghost"
                  size="xs"
                  disabled={keyMutation.isPending}
                  onClick={() => keyMutation.mutate(null)}
                >
                  {t('remove')}
                </Button>
              </div>
            ) : (
              <form
                className="flex h-8 items-center gap-1.5"
                onSubmit={(e) => {
                  e.preventDefault()
                  if (keyInput.trim()) keyMutation.mutate(keyInput.trim())
                }}
              >
                <Input
                  type="password"
                  autoComplete="off"
                  value={keyInput}
                  onChange={(e) => setKeyInput(e.target.value)}
                  placeholder={t('civitaiApiKey')}
                  aria-label={t('civitaiApiKey')}
                  className="h-8 w-48"
                />
                <Button type="submit" size="sm" disabled={!keyInput.trim() || keyMutation.isPending}>
                  {t('save')}
                </Button>
                <a
                  href="https://civitai.com/user/account"
                  target="_blank"
                  rel="noreferrer"
                  className="text-xs text-primary hover:underline"
                >
                  {t('getApiKey')}
                </a>
              </form>
            ))}
        </div>

        <div className="relative flex min-h-0 flex-1 flex-col">
          {selected && (
            <ModelView
              model={selected}
              library={library}
              onBack={() => setSelected(null)}
            />
          )}
          <div className={cn('flex min-h-0 flex-1 flex-col', selected && 'invisible')}>
            <div className="flex flex-wrap items-center gap-2 border-b px-4 py-2">
              <div className="relative min-w-48 flex-1 max-md:basis-full">
                <Search className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted-foreground" />
                <Input
                  type="search"
                  value={text}
                  onChange={(e) => {
                    setText(e.target.value)
                    if (!e.target.value) setSubmitted('')
                  }}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && !e.nativeEvent.isComposing) setSubmitted(text.trim())
                  }}
                  placeholder={t('searchCivitai')}
                  aria-label={t('searchCivitai')}
                  className="pl-8"
                />
              </div>
              <FilterSelect
                label={t('modelType')}
                value={type}
                onChange={setType}
                items={[{ value: '', label: all }, ...(status.data?.types ?? []).map((v) => ({ value: v, label: v }))]}
              />
              <FilterSelect
                label={t('baseModel')}
                value={baseModel}
                onChange={setBaseModel}
                items={[
                  { value: '', label: all },
                  ...(status.data?.base_models ?? []).map((v) => ({ value: v, label: v })),
                ]}
              />
              <FilterSelect
                label={t('sortBy')}
                value={sort}
                onChange={setSort}
                items={SORTS.map((s) => ({ value: s.value, label: t(s.label) }))}
              />
              <FilterSelect
                label={t('timeRange')}
                value={period}
                onChange={setPeriod}
                items={PERIODS.map((p) => ({ value: p.value, label: t(p.label) }))}
              />
            </div>

            <div className="thin-scrollbar min-h-0 flex-1 overflow-y-auto p-4">
              {results.isError && <p className="text-sm text-destructive">{String(results.error)}</p>}
              {results.isSuccess && items.length === 0 && (
                <p className="py-10 text-center text-sm text-muted-foreground">{t('noResults')}</p>
              )}
              <div className="grid grid-cols-[repeat(auto-fill,minmax(10rem,1fr))] gap-3">
                {items.map((m) => {
                  const image = m.versions[0]?.images[0]
                  return (
                    <button
                      key={m.id}
                      type="button"
                      onClick={() => setSelected(m)}
                      className="group overflow-hidden rounded-xl border border-border/60 bg-card text-left transition-shadow [content-visibility:auto] [contain-intrinsic-size:auto_240px] hover:ring-2 hover:ring-primary/70 focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
                    >
                      <CoverImage
                        src={image?.url ?? null}
                        nsfw={(image?.nsfw_level ?? 1) > SFW_MAX_LEVEL}
                        alt={m.name}
                        className="aspect-[3/4] w-full"
                      />
                      <div className="grid gap-0.5 p-2">
                        <span className="line-clamp-2 text-xs font-medium">{m.name}</span>
                        <span className="truncate text-[11px] text-muted-foreground">
                          {m.type} · {m.versions[0]?.base_model}
                        </span>
                      </div>
                    </button>
                  )
                })}
              </div>
              {(results.isFetching || results.hasNextPage) && (
                <div className="flex justify-center py-4">
                  {results.isFetching ? (
                    <Loader2 className="size-4 animate-spin text-muted-foreground" />
                  ) : (
                    <Button type="button" variant="secondary" size="sm" onClick={() => void results.fetchNextPage()}>
                      {t('loadMore')}
                    </Button>
                  )}
                </div>
              )}
            </div>
          </div>
        </div>
      </SheetContent>
    </Sheet>
  )
}

function ModelView({
  model,
  library,
  onBack,
}: {
  model: CivitaiModel
  library: ModelEntry[]
  onBack: () => void
}) {
  const { t } = useTranslation()
  const qc = useQueryClient()
  const downloads = useDownloads()
  const [versionId, setVersionId] = useState(model.versions[0]?.id)
  const [folders, setFolders] = useState<Record<number, string>>({})
  const version = model.versions.find((v) => v.id === versionId) ?? model.versions[0]
  const downloadLabel = (d: ModelDownload) =>
    d.status === 'running' && d.total > 0 ? `${Math.min(100, Math.floor((d.done / d.total) * 100))}%` : t('queued')
  const download = useMutation({
    mutationFn: startDownload,
    onSuccess: () => void qc.invalidateQueries({ queryKey: DOWNLOADS_KEY }),
  })
  const libraryKeys = new Set(library.map(entryKey))
  const latestDownloads = new Map<string, ModelDownload>()
  for (const d of downloads) {
    latestDownloads.set(entryKey(d), d)
  }

  return (
    <div className="thin-scrollbar absolute inset-0 flex flex-col gap-4 overflow-y-auto p-4 *:shrink-0">
      <div className="flex flex-wrap items-center gap-2">
        <Button type="button" variant="ghost" size="icon-sm" aria-label={t('back')} title={t('back')} onClick={onBack}>
          <ArrowLeft />
        </Button>
        <h3 className="min-w-0 flex-1 truncate text-sm font-semibold">{model.name}</h3>
        <a
          href={`https://civitai.com/models/${model.id}${version ? `?modelVersionId=${version.id}` : ''}`}
          target="_blank"
          rel="noreferrer"
          className="flex items-center gap-1 text-xs text-primary hover:underline"
        >
          {t('openOnCivitai')}
          <ExternalLink className="size-3" />
        </a>
      </div>
      <p className="text-xs text-muted-foreground">
        {model.type}
        {model.creator && ` · ${model.creator}`}
      </p>
      {model.versions.length > 1 && (
        <FilterSelect
          label={t('version')}
          value={String(version?.id)}
          onChange={(v) => setVersionId(Number(v))}
          items={model.versions.map((v) => ({ value: String(v.id), label: `${v.name} · ${v.base_model}` }))}
        />
      )}
      {version && (
        <>
          <div className="thin-scrollbar flex gap-2 overflow-x-auto pb-1">
            {version.images.slice(0, 8).map((img) => (
              <CoverImage
                key={img.url}
                src={img.url}
                nsfw={img.nsfw_level > SFW_MAX_LEVEL}
                alt=""
                className="aspect-[3/4] w-36 shrink-0 rounded-lg"
              />
            ))}
          </div>
          {version.trained_words.length > 0 && (
            <div className="grid gap-1">
              <p className="text-xs text-muted-foreground">
                {t(model.is_lora ? 'triggerWords' : 'defaultPrompt')}
              </p>
              <p className="font-mono text-xs break-words select-all">{version.trained_words.join(', ')}</p>
            </div>
          )}
          {version.files.some((f) => f.folders.length === 0) && (
            <p className="text-xs text-muted-foreground">{t('unsupportedBaseModel', { base: version.base_model })}</p>
          )}
          {download.isError && <p className="text-xs break-words text-destructive">{String(download.error)}</p>}
          <div className="grid gap-2">
            {version.files.map((file) => {
              const folder = folders[file.id] ?? file.folders[0]
              const key = folder ? entryKey({ folder, name: file.name }) : ''
              const downloaded = key ? libraryKeys.has(key) : false
              const last = key ? latestDownloads.get(key) : undefined
              const active = last?.status === 'queued' || last?.status === 'running' ? last : undefined
              return (
                <div
                  key={file.id}
                  className="flex flex-wrap items-center gap-2 rounded-lg border border-border/60 bg-card px-3 py-2"
                >
                  <div className="grid min-w-40 flex-1">
                    <span className="truncate font-mono text-xs" title={file.name}>
                      {file.name}
                    </span>
                    <span className="text-[11px] text-muted-foreground tabular-nums">
                      {formatBytes(file.size)}
                      {file.fp && ` · ${file.fp}`}
                    </span>
                  </div>
                  {file.folders.length > 1 && (
                    <FilterSelect
                      label={t('folder')}
                      value={folder}
                      onChange={(v) => setFolders((f) => ({ ...f, [file.id]: v }))}
                      items={file.folders.map((f) => ({ value: f, label: f }))}
                    />
                  )}
                  {downloaded ? (
                    <span className="flex items-center gap-1 text-xs text-emerald-600 dark:text-emerald-400">
                      <Check className="size-3.5" />
                      {t('downloaded')}
                    </span>
                  ) : (
                    <Button
                      type="button"
                      size="sm"
                      disabled={!folder || !!active || download.isPending}
                      onClick={() => download.mutate({ version_id: version.id, file_id: file.id, folder })}
                    >
                      {active ? <Loader2 className="animate-spin" /> : <Download />}
                      {active ? downloadLabel(active) : t('download')}
                    </Button>
                  )}
                  {last?.status === 'error' && (
                    <p className="w-full text-xs break-words text-destructive">{last.error}</p>
                  )}
                </div>
              )
            })}
            {version.files.length === 0 && <p className="text-xs text-muted-foreground">{t('noSafetensorsFiles')}</p>}
          </div>
        </>
      )}
    </div>
  )
}
