import { ChevronLeft, ChevronRight, SlidersHorizontal, X } from 'lucide-react'
import { useEffect, useRef } from 'react'
import { imageUrl, type ImageMeta } from '@/api/client'
import { HistoryImageContextMenu } from '@/components/HistoryImageContextMenu'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'

interface HistoryStageProps {
  images: ImageMeta[]
  selected: ImageMeta
  onSelect: (id: string) => void
  onDelete: (id: string) => void
  onClose: () => void
  onOpenMobileInspector?: () => void
}

export function HistoryStage({
  images,
  selected,
  onSelect,
  onDelete,
  onClose,
  onOpenMobileInspector,
}: HistoryStageProps) {
  const stripRef = useRef<HTMLDivElement>(null)
  const thumbRefs = useRef<Map<string, HTMLButtonElement>>(new Map())

  const idx = images.findIndex((m) => m.id === selected.id)
  const hasPrev = idx > 0
  const hasNext = idx >= 0 && idx < images.length - 1

  useEffect(() => {
    const activeBtn = thumbRefs.current.get(selected.id)
    activeBtn?.scrollIntoView({ behavior: 'smooth', inline: 'center', block: 'nearest' })
  }, [selected.id])

  return (
    <section
      aria-label="Past image viewer"
      className="canvas-grid relative flex h-full min-h-0 min-w-0 flex-1 flex-col overflow-hidden border-b md:border-r md:border-b-0"
    >
      <div className="pointer-events-none absolute inset-x-3 top-3 z-10 flex items-center justify-end gap-2">
        <div className="pointer-events-auto flex items-center gap-1.5">
          {onOpenMobileInspector && (
            <Button
              type="button"
              variant="secondary"
              size="sm"
              className="gap-1 border border-border/80 shadow-sm md:hidden"
              onClick={onOpenMobileInspector}
            >
              <SlidersHorizontal className="size-3.5" />
              Params
            </Button>
          )}
          <Button
            type="button"
            variant="secondary"
            size="icon-sm"
            className="border border-border/80 shadow-sm"
            onClick={onClose}
            title="Close viewer (Esc)"
            aria-label="Close viewer"
          >
            <X />
          </Button>
        </div>
      </div>

      <div className="flex min-h-0 flex-1 items-center justify-center px-4 pt-4 pb-28 sm:pb-32">
        <HistoryImageContextMenu onDelete={() => onDelete(selected.id)}>
          <img
            src={imageUrl(selected.id)}
            alt={selected.prompt}
            className="max-h-full max-w-full rounded-xl object-contain shadow-lg"
          />
        </HistoryImageContextMenu>
      </div>

      <div className="pointer-events-none absolute inset-x-4 bottom-4 z-20 flex justify-center">
        <div className="pointer-events-auto flex max-w-full items-center gap-1.5 rounded-2xl border border-border/80 bg-background/85 p-2 shadow-xl backdrop-blur-xl dark:bg-card/85">
          <Button
            type="button"
            variant="ghost"
            size="icon-sm"
            disabled={!hasPrev}
            onClick={() => hasPrev && onSelect(images[idx - 1].id)}
            title="Previous image (←)"
            aria-label="Previous image"
          >
            <ChevronLeft />
          </Button>

          <div
            ref={stripRef}
            onWheel={(e) => {
              if (e.deltaY !== 0 && stripRef.current) {
                stripRef.current.scrollLeft += e.deltaY
              }
            }}
            className="thin-scrollbar flex items-center gap-2 overflow-x-auto p-1.5"
          >
            {images.map((m) => {
              const active = m.id === selected.id
              return (
                <HistoryImageContextMenu key={m.id} onDelete={() => onDelete(m.id)}>
                  <button
                    ref={(el) => {
                      if (el) thumbRefs.current.set(m.id, el)
                      else thumbRefs.current.delete(m.id)
                    }}
                    type="button"
                    title={m.prompt}
                    onClick={() => onSelect(m.id)}
                    className={cn(
                      'h-12 w-12 shrink-0 overflow-hidden rounded-lg transition-all focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none sm:h-14 sm:w-14',
                      active
                        ? 'opacity-100 ring-2 ring-primary ring-offset-2 ring-offset-background'
                        : 'opacity-65 hover:opacity-100',
                    )}
                  >
                    <img
                      src={imageUrl(m.id)}
                      alt={m.prompt}
                      loading="lazy"
                      className="h-full w-full object-cover"
                    />
                  </button>
                </HistoryImageContextMenu>
              )
            })}
          </div>

          <Button
            type="button"
            variant="ghost"
            size="icon-sm"
            disabled={!hasNext}
            onClick={() => hasNext && onSelect(images[idx + 1].id)}
            title="Next image (→)"
            aria-label="Next image"
          >
            <ChevronRight />
          </Button>
        </div>
      </div>
    </section>
  )
}
