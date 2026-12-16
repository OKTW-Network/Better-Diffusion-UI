import { Popover } from '@base-ui/react/popover'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { Loader2, RefreshCw, Settings2 } from 'lucide-react'
import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { refreshDanbooruTags } from '@/api/client'
import { Button } from '@/components/ui/button'
import { Switch } from '@/components/ui/switch'
import type { AssistSettings } from '@/components/usePromptAssist'
import { DANBOORU_KEY, TAG_CATEGORIES, tagText, type Suggestion, type TagCategory } from '@/lib/promptAssist'
import { cn } from '@/lib/utils'
import type { FloatingPromptBarProps } from '@/types'

const CATEGORY_COLORS: Record<TagCategory, string> = {
  quality: 'text-pink-600 dark:text-pink-400',
  general: 'text-sky-600 dark:text-sky-400',
  artist: 'text-red-600 dark:text-red-400',
  copyright: 'text-violet-600 dark:text-violet-400',
  character: 'text-emerald-600 dark:text-emerald-400',
  meta: 'text-orange-600 dark:text-orange-400',
}

const CATEGORY_KEYS = {
  quality: 'tagQuality',
  general: 'tagGeneral',
  artist: 'tagArtist',
  copyright: 'tagCopyright',
  character: 'tagCharacter',
  meta: 'tagMeta',
} as const satisfies Record<TagCategory, string>

const compact = new Intl.NumberFormat(undefined, { notation: 'compact', maximumFractionDigits: 1 })

export function SuggestionList({
  items,
  index,
  onPick,
  onHover,
}: {
  items: Suggestion[]
  index: number
  onPick: (tag: Suggestion) => void
  onHover: (index: number) => void
}) {
  const { t } = useTranslation()
  const ref = useRef<HTMLDivElement>(null)
  const [maxHeight, setMaxHeight] = useState<number>()
  useLayoutEffect(() => {
    const vv = window.visualViewport
    const anchor = ref.current?.parentElement
    const fit = () => {
      if (anchor) setMaxHeight(Math.max(64, anchor.getBoundingClientRect().top - (vv?.offsetTop ?? 0) - 16))
    }
    fit()
    const observer = anchor ? new ResizeObserver(fit) : null
    if (anchor && observer) observer.observe(anchor)
    vv?.addEventListener('resize', fit)
    vv?.addEventListener('scroll', fit)
    return () => {
      observer?.disconnect()
      vv?.removeEventListener('resize', fit)
      vv?.removeEventListener('scroll', fit)
    }
  }, [])
  useEffect(() => {
    const list = ref.current
    const item = list?.children[index] as HTMLElement | undefined
    if (!list || !item) return
    const top = index === 0 ? 0 : item.offsetTop
    const bottom = item.offsetTop + item.offsetHeight - list.clientHeight
    list.scrollTop = Math.min(Math.max(list.scrollTop, bottom), top)
  }, [index, items])
  return (
    <div
      ref={ref}
      style={{ maxHeight }}
      role="presentation"
      onMouseDown={(e) => e.preventDefault()}
      className="thin-scrollbar pointer-events-auto absolute bottom-full left-0 z-30 mb-2 w-full max-w-sm overflow-y-auto overscroll-contain rounded-xl border border-border/80 bg-popover/95 p-1 text-popover-foreground shadow-xl backdrop-blur-xl"
    >
      {items.map((tag, i) => (
        <button
          key={`${tag.category}:${tag.name}`}
          type="button"
          tabIndex={-1}
          onClick={() => onPick(tag)}
          onMouseMove={i === index ? undefined : () => onHover(i)}
          className={cn(
            'flex w-full cursor-pointer items-center gap-2 rounded-md px-2 py-1.5 text-left text-sm desktop:py-1 desktop:text-xs',
            i === index && 'bg-accent text-accent-foreground',
          )}
        >
          <span className={cn('size-2 shrink-0 rounded-full bg-current', CATEGORY_COLORS[tag.category])} />
          <span className="min-w-0 flex-1 truncate">{tagText(tag)}</span>
          <span className={cn('shrink-0 text-[10px] font-medium', CATEGORY_COLORS[tag.category])}>
            {t(CATEGORY_KEYS[tag.category])}
          </span>
          {tag.count !== undefined && (
            <span className="w-10 shrink-0 text-right text-[10px] text-muted-foreground tabular-nums">
              {compact.format(tag.count)}
            </span>
          )}
        </button>
      ))}
    </div>
  )
}

export function PromptAssistMenu({
  settings,
  setSettings,
  danbooruQuery,
  a1111Prompt,
  onA1111PromptChange,
}: AssistSettings & Pick<FloatingPromptBarProps, 'a1111Prompt' | 'onA1111PromptChange'>) {
  const { t, i18n } = useTranslation()
  const qc = useQueryClient()
  const refresh = useMutation({
    mutationFn: refreshDanbooruTags,
    onSuccess: (data) => qc.setQueryData(DANBOORU_KEY, data),
  })
  const data = danbooruQuery.data
  const loading = danbooruQuery.isFetching || refresh.isPending
  let status = t('danbooruTagsNotLoaded')
  if (loading) status = t('danbooruTagsLoading')
  else if (refresh.error ?? danbooruQuery.error) status = t('danbooruTagsFailed')
  else if (data)
    status = t('danbooruTagsInfo', {
      count: data.tags.length,
      date: new Date(data.fetched_at * 1000).toLocaleDateString(i18n.language),
    })
  const toggle = (c: TagCategory, on: boolean) =>
    setSettings({ ...settings, sources: { ...settings.sources, [c]: on } })

  return (
    <Popover.Root>
      <Popover.Trigger
        render={
          <Button
            type="button"
            variant="ghost"
            size="xs"
            title={t('promptAssist')}
            aria-label={t('promptAssist')}
            className="h-8 px-2 text-muted-foreground hover:text-foreground desktop:h-6 desktop:px-1.5"
          />
        }
      >
        <Settings2 className="size-3" />
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Positioner side="top" align="end" sideOffset={8} className="isolate z-[60]">
          <Popover.Popup className="flex w-72 flex-col gap-3 rounded-xl bg-popover p-3 text-sm text-popover-foreground shadow-md ring-1 ring-foreground/10 outline-none duration-100 origin-(--transform-origin) data-open:animate-in data-open:fade-in-0 data-open:zoom-in-95 data-closed:animate-out data-closed:fade-out-0 data-closed:zoom-out-95 desktop:text-xs">
            {a1111Prompt != null && (
              <SwitchRow
                id="prompt-assist-a1111"
                label={t('a1111Prompt')}
                checked={a1111Prompt}
                onChange={onA1111PromptChange}
              />
            )}
            <SwitchRow
              id="prompt-assist-comma-space"
              label={t('autoSpaceAfterComma')}
              checked={settings.autoSpaceAfterComma}
              onChange={(v) => setSettings({ ...settings, autoSpaceAfterComma: v })}
            />
            <SwitchRow
              id="prompt-assist-trailing-comma"
              label={t('removeTrailingComma')}
              checked={settings.removeTrailingComma}
              onChange={(v) => setSettings({ ...settings, removeTrailingComma: v })}
            />
            <SwitchRow
              id="prompt-assist-extra-spaces"
              label={t('removeExtraSpaces')}
              checked={settings.removeExtraSpaces}
              onChange={(v) => setSettings({ ...settings, removeExtraSpaces: v })}
            />
            <div className="flex flex-col gap-2">
              <span className="text-xs font-medium text-muted-foreground">{t('autocomplete')}</span>
              {TAG_CATEGORIES.map((c) => (
                <SwitchRow
                  key={c}
                  id={`prompt-assist-${c}`}
                  label={
                    <>
                      <span className={cn('size-2 rounded-full bg-current', CATEGORY_COLORS[c])} />
                      {c === 'quality' ? t('qualityTags') : `Danbooru ${t(CATEGORY_KEYS[c])}`}
                    </>
                  }
                  checked={settings.sources[c]}
                  onChange={(v) => toggle(c, v)}
                />
              ))}
            </div>
            <div className="flex items-center gap-2 border-t border-border/60 pt-2 text-xs text-muted-foreground">
              <span className="min-w-0 flex-1 break-words">{status}</span>
              <Button
                type="button"
                variant="outline"
                size="xs"
                disabled={loading}
                onClick={() => refresh.mutate()}
                className="gap-1"
              >
                {loading ? <Loader2 className="size-3 animate-spin" /> : <RefreshCw className="size-3" />}
                {t('refresh')}
              </Button>
            </div>
          </Popover.Popup>
        </Popover.Positioner>
      </Popover.Portal>
    </Popover.Root>
  )
}

function SwitchRow({
  id,
  label,
  checked,
  onChange,
}: {
  id: string
  label: ReactNode
  checked: boolean
  onChange: (v: boolean) => void
}) {
  return (
    <div className="flex items-center justify-between gap-3">
      <label htmlFor={id} className="flex cursor-pointer items-center gap-2">
        {label}
      </label>
      <Switch id={id} checked={checked} onCheckedChange={onChange} />
    </div>
  )
}
