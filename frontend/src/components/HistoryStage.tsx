import { ChevronLeft, ChevronRight, Download, SlidersHorizontal, Trash2, X } from 'lucide-react'
import { useLayoutEffect, useRef } from 'react'
import { useTranslation } from 'react-i18next'
import { imageUrl, type ImageMeta } from '@/api/client'
import { HistoryImageContextMenu } from '@/components/HistoryImageContextMenu'
import { Button, buttonVariants } from '@/components/ui/button'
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
  const { t } = useTranslation()
  const stripRef = useRef<HTMLDivElement>(null)
  const thumbRefs = useRef<Map<string, HTMLButtonElement>>(new Map())
  const touchStartRef = useRef<{ x: number; y: number } | null>(null)

  const idx = images.findIndex((m) => m.id === selected.id)
  const hasPrev = idx > 0
  const hasNext = idx >= 0 && idx < images.length - 1

  const mountedRef = useRef(false)
  useLayoutEffect(() => {
    const activeBtn = thumbRefs.current.get(selected.id)
    activeBtn?.scrollIntoView({
      behavior: mountedRef.current ? 'smooth' : 'instant',
      inline: 'center',
      block: 'nearest',
    })
    mountedRef.current = true
  }, [selected.id])

  return (
    <section
      aria-label={t('pastImageViewer')}
      className="canvas-grid relative flex h-full min-h-0 min-w-0 flex-1 flex-col overflow-hidden desktop:border-r"
    >
      <div className="pointer-events-none absolute top-[max(0.75rem,env(safe-area-inset-top))] right-[max(0.75rem,env(safe-area-inset-right))] left-[max(0.75rem,env(safe-area-inset-left))] z-10 flex items-center justify-between gap-2">
        <div className="pointer-events-auto flex items-center gap-1.5">
          {idx >= 0 && (
            <span className="rounded-full border border-border/80 bg-background/85 px-2.5 py-1 text-xs tabular-nums shadow-sm backdrop-blur-md dark:bg-card/85">
              {idx + 1} / {images.length}
            </span>
          )}
        </div>

        <div className="pointer-events-auto flex items-center gap-1.5">
          {onOpenMobileInspector && (
            <Button
              type="button"
              variant="secondary"
              size="sm"
              className="h-9 gap-1 border border-border/80 px-3 shadow-sm desktop:hidden"
              onClick={onOpenMobileInspector}
            >
              <SlidersHorizontal className="size-3.5" />
              {t('params')}
            </Button>
          )}
          <a
            href={imageUrl(selected.id)}
            download={`${selected.id}.png`}
            title={t('downloadImage')}
            aria-label={t('downloadImage')}
            className={cn(
              buttonVariants({ variant: 'secondary', size: 'icon-sm' }),
              'size-9 border border-border/80 shadow-sm desktop:size-7',
            )}
          >
            <Download className="size-3.5" />
          </a>
          <Button
            type="button"
            variant="secondary"
            size="icon-sm"
            className="size-9 border border-border/80 text-destructive shadow-sm hover:text-destructive desktop:size-7"
            onClick={() => onDelete(selected.id)}
            title={t('deleteImage')}
            aria-label={t('deleteImage')}
          >
            <Trash2 className="size-3.5" />
          </Button>
          <Button
            type="button"
            variant="secondary"
            size="icon-sm"
            className="size-9 border border-border/80 shadow-sm desktop:size-7"
            onClick={onClose}
            title={t('closeViewerEsc')}
            aria-label={t('closeViewer')}
          >
            <X />
          </Button>
        </div>
      </div>

      <div
        onTouchStart={(e) => {
          if (e.touches.length === 1 && (window.visualViewport?.scale ?? 1) <= 1.05) {
            const touch = e.touches[0]
            touchStartRef.current = { x: touch.clientX, y: touch.clientY }
          } else {
            touchStartRef.current = null
          }
        }}
        onTouchEnd={(e) => {
          const start = touchStartRef.current
          touchStartRef.current = null
          if (!start || e.changedTouches.length !== 1) return
          const touch = e.changedTouches[0]
          const dx = touch.clientX - start.x
          const dy = touch.clientY - start.y
          if (Math.abs(dx) > 50 && Math.abs(dx) > Math.abs(dy) * 1.5) {
            if (dx > 0 && hasPrev) onSelect(images[idx - 1].id)
            else if (dx < 0 && hasNext) onSelect(images[idx + 1].id)
          }
        }}
        className="flex min-h-0 flex-1 items-center justify-center px-4 pt-[calc(3.5rem+env(safe-area-inset-top))] pb-[calc(7.5rem+env(safe-area-inset-bottom))] desktop:pt-4 desktop:pb-32"
      >
        <img
          src={imageUrl(selected.id)}
          alt={selected.prompt}
          className="max-h-full max-w-full rounded-xl object-contain shadow-lg"
        />
      </div>

      <div className="pointer-events-none absolute right-[max(0.75rem,env(safe-area-inset-right))] bottom-[max(0.75rem,env(safe-area-inset-bottom))] left-[max(0.75rem,env(safe-area-inset-left))] z-20 flex justify-center desktop:inset-x-4 desktop:bottom-4">
        <div className="pointer-events-auto flex max-w-full items-center gap-1.5 rounded-2xl border border-border/80 bg-background/85 p-2 shadow-xl backdrop-blur-xl dark:bg-card/85">
          <Button
            type="button"
            variant="ghost"
            size="icon-sm"
            disabled={!hasPrev}
            onClick={() => hasPrev && onSelect(images[idx - 1].id)}
            title={t('prevImageKey')}
            aria-label={t('prevImage')}
            className="size-9 shrink-0 desktop:size-7"
          >
            <ChevronLeft />
          </Button>

          <div
            ref={stripRef}
            data-history-list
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
                <HistoryImageContextMenu key={m.id} imageId={m.id} onDelete={() => onDelete(m.id)}>
                  <button
                    ref={(el) => {
                      if (el) thumbRefs.current.set(m.id, el)
                      else thumbRefs.current.delete(m.id)
                    }}
                    type="button"
                    title={m.prompt}
                    onClick={() => onSelect(m.id)}
                    data-history-thumb={m.id}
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
            title={t('nextImageKey')}
            aria-label={t('nextImage')}
            className="size-9 shrink-0 desktop:size-7"
          >
            <ChevronRight />
          </Button>
        </div>
      </div>
    </section>
  )
}
