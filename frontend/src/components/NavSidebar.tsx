import { Bookmark, Boxes, History, X } from 'lucide-react'
import type { ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { thumbnailUrl, type ImageMeta } from '@/api/client'
import { HistoryImageContextMenu } from '@/components/HistoryImageContextMenu'
import { VirtualThumbList } from '@/components/VirtualThumbList'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'

export type NavSection = 'history' | 'models' | 'profiles'

const SECTIONS = [
  { id: 'history', icon: History, label: 'history' },
  { id: 'models', icon: Boxes, label: 'modelManager' },
  { id: 'profiles', icon: Bookmark, label: 'profiles' },
] as const

const LOADING_SLOTS = [0, 1, 2, 3]

interface NavSidebarProps {
  section: NavSection | null
  onSectionChange: (section: NavSection | null) => void
  images: ImageMeta[]
  isLoading: boolean
  selectedId: string | null
  onSelect: (id: string) => void
  onDelete: (id: string) => void
  models: ReactNode
  profiles: ReactNode
  onClose?: () => void
  className?: string
}

export function NavSidebar({
  section,
  onSectionChange,
  images,
  isLoading,
  selectedId,
  onSelect,
  onDelete,
  models,
  profiles,
  onClose,
  className,
}: NavSidebarProps) {
  const { t } = useTranslation()
  const active = SECTIONS.find((s) => s.id === section)

  let content: ReactNode = null
  if (section === 'models') {
    content = models
  } else if (section === 'profiles') {
    content = profiles
  } else if (section === 'history') {
    if (isLoading && images.length === 0) {
      content = (
        <div aria-busy="true" className="grid grid-cols-2 content-start gap-2 p-3">
          {LOADING_SLOTS.map((slot) => (
            <div
              key={slot}
              className="aspect-square animate-pulse rounded-lg border border-border/40 bg-muted/50"
            />
          ))}
          <span className="sr-only">{t('loadingHistory')}</span>
        </div>
      )
    } else if (images.length === 0) {
      content = (
        <div className="thin-scrollbar flex min-h-0 flex-1 flex-col overflow-y-auto p-4 text-center">
          <div className="my-auto flex w-full flex-col items-center gap-3 rounded-2xl border border-dashed border-border/80 bg-muted/20 px-4 py-8">
            <div className="flex size-11 items-center justify-center rounded-full bg-muted text-muted-foreground">
              <History className="size-5" aria-hidden="true" />
            </div>
            <div className="grid gap-1">
              <p className="text-sm font-medium">{t('noHistoryYet')}</p>
              <p className="text-xs leading-relaxed text-muted-foreground">{t('historyEmptyHint')}</p>
            </div>
          </div>
        </div>
      )
    } else {
      content = (
        <VirtualThumbList
          items={images}
          getKey={(m) => m.id}
          columns={2}
          gap={8}
          padding={12}
          estimateSize={112}
          activeIndex={selectedId ? images.findIndex((m) => m.id === selectedId) : -1}
          className="thin-scrollbar min-h-0 flex-1 overflow-y-auto px-3"
        >
          {(m) => (
            <HistoryImageContextMenu key={m.id} imageId={m.id} onDelete={() => onDelete(m.id)}>
              <button
                type="button"
                title={m.prompt}
                aria-current={m.id === selectedId || undefined}
                onClick={() => onSelect(m.id)}
                className={cn(
                  'group aspect-square overflow-hidden rounded-lg border border-border/60 bg-muted/40 transition-shadow focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none',
                  m.id === selectedId
                    ? 'ring-2 ring-primary ring-offset-2 ring-offset-background'
                    : 'hover:ring-2 hover:ring-primary/70',
                )}
              >
                <img
                  src={thumbnailUrl(m.id)}
                  alt={m.prompt}
                  loading="lazy"
                  decoding="async"
                  className="h-full w-full object-cover transition-transform duration-150 group-hover:scale-105"
                />
              </button>
            </HistoryImageContextMenu>
          )}
        </VirtualThumbList>
      )
    }
  }

  return (
    <nav aria-label={t('menu')} className={cn('flex h-full min-h-0 shrink-0', className)}>
      <div className="flex w-12 shrink-0 flex-col items-center gap-1 border-r bg-card/50 py-2">
        {SECTIONS.map(({ id, icon: Icon, label }) => (
          <Button
            key={id}
            type="button"
            variant={section === id ? 'secondary' : 'ghost'}
            size="icon-lg"
            aria-label={t(label)}
            aria-pressed={section === id}
            title={t(label)}
            onClick={() => onSectionChange(section === id ? null : id)}
          >
            <Icon className="size-4.5" />
          </Button>
        ))}
      </div>

      {active && (
        <section
          aria-label={t(active.label)}
          className="flex w-64 min-h-0 flex-col border-r bg-card/50"
        >
          <div className="flex h-12 shrink-0 items-center justify-between gap-2 border-b px-3">
            <h2 className="truncate text-sm font-semibold">{t(active.label)}</h2>
            {onClose && (
              <Button
                type="button"
                variant="ghost"
                size="icon-sm"
                aria-label={t('closePanel')}
                title={t('closePanel')}
                className="size-9"
                onClick={onClose}
              >
                <X />
              </Button>
            )}
          </div>
          {content}
        </section>
      )}
    </nav>
  )
}
