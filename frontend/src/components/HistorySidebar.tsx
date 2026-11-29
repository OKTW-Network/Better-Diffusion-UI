import { imageUrl, type ImageMeta } from '@/api/client'
import { HistoryImageContextMenu } from '@/components/HistoryImageContextMenu'

interface HistorySidebarProps {
  images: ImageMeta[]
  isLoading: boolean
  onSelect: (id: string) => void
  onDelete: (id: string) => void
}

export function HistorySidebar({ images, isLoading, onSelect, onDelete }: HistorySidebarProps) {
  return (
    <aside
      aria-label="Past generated images"
      className="hidden h-full min-h-0 w-20 shrink-0 flex-col border-r bg-card/50 desktop:flex lg:w-24"
    >
      <div className="thin-scrollbar flex min-h-0 flex-1 flex-col gap-2 overflow-y-auto p-2">
        {isLoading && images.length === 0 && (
          <p className="py-6 text-center text-[11px] text-muted-foreground">Loading…</p>
        )}

        {!isLoading && images.length === 0 && (
          <p className="py-8 text-center text-[11px] leading-relaxed text-muted-foreground">
            No images yet
          </p>
        )}

        {images.map((m) => (
          <HistoryImageContextMenu key={m.id} imageId={m.id} onDelete={() => onDelete(m.id)}>
            <button
              type="button"
              title={m.prompt}
              onClick={() => onSelect(m.id)}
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
        ))}
      </div>
    </aside>
  )
}
