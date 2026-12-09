import { History } from 'lucide-react'
import type { ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { imageUrl, type ImageMeta } from '@/api/client'
import { HistoryImageContextMenu } from '@/components/HistoryImageContextMenu'
import { VirtualThumbList } from '@/components/VirtualThumbList'

const LOADING_SLOTS = [0, 1, 2]

interface HistorySidebarProps {
  images: ImageMeta[]
  isLoading: boolean
  onSelect: (id: string) => void
  onDelete: (id: string) => void
}

export function HistorySidebar({ images, isLoading, onSelect, onDelete }: HistorySidebarProps) {
  const { t } = useTranslation()
  let content: ReactNode
  if (isLoading && images.length === 0) {
    content = (
      <div aria-busy="true" className="flex flex-col gap-2 p-2">
        {LOADING_SLOTS.map((slot) => (
          <div
            key={slot}
            className="aspect-square w-full shrink-0 animate-pulse rounded-lg border border-border/40 bg-muted/50"
          />
        ))}
        <span className="sr-only">{t('loadingHistory')}</span>
      </div>
    )
  } else if (images.length === 0) {
    content = (
      <div
        title={t('historyEmptyHint')}
        className="flex flex-1 flex-col items-center justify-center gap-2 px-3 py-2 text-center select-none"
      >
        <div className="flex size-10 items-center justify-center rounded-xl border border-dashed border-border/80 bg-muted/40 text-muted-foreground">
          <History className="size-4" aria-hidden="true" />
        </div>
        <span className="text-[11px] leading-snug text-muted-foreground">{t('noHistory')}</span>
      </div>
    )
  } else {
    content = (
      <VirtualThumbList
        data-history-list
        items={images}
        getKey={(m) => m.id}
        gap={8}
        padding={8}
        estimateSize={64}
        className="thin-scrollbar min-h-0 flex-1 overflow-y-auto px-2"
      >
        {(m) => (
          <HistoryImageContextMenu key={m.id} imageId={m.id} onDelete={() => onDelete(m.id)}>
            <button
              type="button"
              title={m.prompt}
              onClick={() => onSelect(m.id)}
              data-history-thumb={m.id}
              className="group relative aspect-square w-full shrink-0 overflow-hidden rounded-lg border border-border/60 bg-muted/40 transition-all hover:ring-2 hover:ring-primary/70 focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
            >
              <img
                src={imageUrl(m.id)}
                alt={m.prompt}
                loading="lazy"
                className="h-full w-full object-cover transition-transform duration-150 group-hover:scale-105"
              />
            </button>
          </HistoryImageContextMenu>
        )}
      </VirtualThumbList>
    )
  }

  return (
    <aside
      aria-label={t('pastImages')}
      className="hidden h-full min-h-0 w-20 shrink-0 flex-col border-r bg-card/50 desktop:flex lg:w-24"
    >
      {content}
    </aside>
  )
}
