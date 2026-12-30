import { ArrowLeft, Download, ImageIcon, Info, Menu, SlidersHorizontal, Sparkles, Trash2, X } from 'lucide-react'
import { useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { imageUrl, type ImageMeta, type Job } from '@/api/client'
import { FloatingPromptBar, type FloatingPromptBarProps } from '@/components/FloatingPromptBar'
import { Button, buttonVariants } from '@/components/ui/button'
import { stageLabel } from '@/i18n'
import { cn } from '@/lib/utils'

const ACTION_CLASS = 'size-9 border border-border/80 shadow-sm desktop:size-7'
const STAGE_FRAME_CLASS = 'rounded-xl shadow-lg ring-1 ring-foreground/20'
const GRID_GAP = 12

function computeBatchGridLayout(
  count: number,
  stageW: number,
  stageH: number,
  imgW: number,
  imgH: number,
): { cols: number; cellW: number; cellH: number } {
  const ratio = imgW > 0 && imgH > 0 ? imgW / imgH : 1
  const hi = Math.ceil(Math.sqrt(count))
  const lo = Math.ceil(count / hi)
  const candidates = hi === lo ? [hi] : [hi, lo]
  let best = { cols: hi, cellW: 0, cellH: 0 }
  for (const cols of candidates) {
    const rows = Math.ceil(count / cols)
    const maxW = (stageW - GRID_GAP * (cols - 1)) / cols
    const maxH = (stageH - GRID_GAP * (rows - 1)) / rows
    if (maxW <= 0 || maxH <= 0) continue
    const cellW = Math.min(maxW, maxH * ratio)
    const cellH = cellW / ratio
    if (cellW * cellH > best.cellW * best.cellH) {
      best = { cols, cellW, cellH }
    }
  }
  return best
}

interface GenerationStageProps {
  image: ImageMeta | null
  batchImages: ImageMeta[]
  isHistory: boolean
  batchPosition?: { index: number; total: number } | null
  busy: boolean
  job: Job | null
  activeSummary?: string
  promptBarProps: FloatingPromptBarProps
  inspector?: ReactNode
  onSelectBatchImage: (id: string) => void
  onBackToGrid: () => void
  onClose: () => void
  onDelete: (id: string) => void
  onNavigate: (delta: -1 | 1) => void
  onOpenInspector: () => void
  onOpenMobileMenu: () => void
  onOpenMobileSettings: () => void
}

export function GenerationStage({
  image,
  batchImages,
  isHistory,
  batchPosition = null,
  busy,
  job,
  activeSummary,
  promptBarProps,
  inspector,
  onSelectBatchImage,
  onBackToGrid,
  onClose,
  onDelete,
  onNavigate,
  onOpenInspector,
  onOpenMobileMenu,
  onOpenMobileSettings,
}: GenerationStageProps) {
  const { t } = useTranslation()
  const touchStartRef = useRef<{ x: number; y: number } | null>(null)
  const mainRef = useRef<HTMLElement>(null)
  const gridBoxRef = useRef<HTMLDivElement>(null)
  const [gridBoxSize, setGridBoxSize] = useState({ width: 0, height: 0 })

  // Track full prompt bar + status card height for ParamsInspectorPanel only; the stage uses a fixed collapsed-bar safe zone.
  useLayoutEffect(() => {
    const main = mainRef.current
    const bar = main?.querySelector<HTMLElement>('[data-prompt-bar]')
    if (!main || !bar) return
    let lastSpace = ''
    const measure = () => {
      const tops = [bar, ...bar.querySelectorAll('[data-status-card]')].map((el) => el.getBoundingClientRect().top)
      const space = `${main.getBoundingClientRect().bottom - Math.min(...tops)}px`
      if (space !== lastSpace) {
        lastSpace = space
        main.style.setProperty('--prompt-bar-space', space)
      }
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(bar)
    observer.observe(main)
    return () => observer.disconnect()
  }, [busy])
  const isBatchZoomed = batchPosition !== null
  const gridBatchSize = busy && job ? (job.params.batch_size ?? 1) : batchImages.length
  const isBatchGrid = !isHistory && !isBatchZoomed && gridBatchSize > 1
  const generating = busy && !isHistory && !isBatchZoomed && !isBatchGrid ? job : null
  const shownImage = generating || isBatchGrid ? null : image
  const generatingLabel = busy ? stageLabel(job?.stage) : ''
  const gridDims = busy && job ? job.params : batchImages[0]

  useLayoutEffect(() => {
    if (!isBatchGrid) return
    const el = gridBoxRef.current
    if (!el) return
    const update = () => {
      const { width, height } = el.getBoundingClientRect()
      setGridBoxSize((cur) =>
        cur.width === width && cur.height === height ? cur : { width, height },
      )
    }
    update()
    const observer = new ResizeObserver(update)
    observer.observe(el)
    return () => observer.disconnect()
  }, [isBatchGrid])

  let stageContent: ReactNode = null
  if (isBatchGrid && gridDims) {
    const { width, height } = gridDims
    const cellCount = busy ? gridBatchSize : batchImages.length
    const layout = computeBatchGridLayout(
      cellCount,
      gridBoxSize.width,
      gridBoxSize.height,
      width,
      height,
    )
    const cellW = Math.floor(layout.cellW)
    const cellH = Math.floor(layout.cellH)
    const previews = job?.previews ?? []
    stageContent = (
      <div ref={gridBoxRef} className="flex size-full min-h-0 min-w-0 items-center justify-center">
        {cellW > 0 && cellH > 0 && (
          <div
            className="grid"
            style={{
              gridTemplateColumns: `repeat(${layout.cols}, ${cellW}px)`,
              gap: `${GRID_GAP}px`,
            }}
          >
            {busy
              ? Array.from({ length: gridBatchSize }, (_, idx) => {
                  const previewUrl = previews[idx]
                  if (previewUrl) {
                    return (
                      <div
                        key={`active-${idx}`}
                        className={cn(STAGE_FRAME_CLASS, 'relative overflow-hidden bg-muted/40')}
                        style={{ width: cellW, height: cellH }}
                      >
                        <img
                          src={previewUrl}
                          alt={t('generationPreview')}
                          className="absolute inset-0 size-full object-cover"
                        />
                        <span className="pointer-events-none absolute top-2 left-2 rounded-md bg-black/55 px-1.5 py-0.5 text-[10px] font-medium text-white tabular-nums backdrop-blur-xs">
                          #{idx + 1}
                        </span>
                      </div>
                    )
                  }
                  return (
                    <div
                      key={`active-${idx}`}
                      className="flex flex-col items-center justify-center gap-2 overflow-hidden rounded-xl border border-dashed border-primary/40 bg-linear-to-b from-background/90 to-muted/85 p-3 text-center shadow-md dark:from-card/85 dark:to-background/70"
                      style={{ width: cellW, height: cellH }}
                    >
                      <ImageIcon className="size-5 text-muted-foreground" aria-hidden="true" />
                      <p className="truncate text-[11px] font-medium text-foreground/80">
                        #{idx + 1} · {generatingLabel}
                      </p>
                    </div>
                  )
                })
              : batchImages.map((completed, idx) => (
                  <button
                    key={completed.id}
                    type="button"
                    onClick={() => onSelectBatchImage(completed.id)}
                    className={cn(
                      STAGE_FRAME_CLASS,
                      'group relative overflow-hidden bg-muted/40 focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none',
                    )}
                    style={{ width: cellW, height: cellH }}
                  >
                    <img
                      src={imageUrl(completed.id)}
                      alt={completed.prompt}
                      decoding="async"
                      className="absolute inset-0 size-full object-cover transition-transform duration-150 group-hover:scale-[1.02]"
                    />
                    <div className="pointer-events-none absolute inset-x-0 bottom-0 flex items-center justify-between gap-2 bg-linear-to-t from-black/65 via-black/30 to-transparent px-2.5 pt-6 pb-2 text-[11px] font-medium text-white opacity-0 transition-opacity group-hover:opacity-100 group-focus-visible:opacity-100">
                      <span className="tabular-nums">#{idx + 1}</span>
                      <span className="truncate font-mono opacity-90">{completed.seed}</span>
                    </div>
                  </button>
                ))}
          </div>
        )}
      </div>
    )
  } else if (generating) {
    const { width, height } = generating.params
    const previewUrl = generating.previews?.[0]
    // the preview is at most 512px, so size its box like the final image (natural size, fit to the stage)
    const style = {
      width: `min(${width}px, 100cqw, 100cqh * ${width} / ${height})`,
      aspectRatio: `${width} / ${height}`,
    }
    stageContent = (
      <div className="flex size-full items-center justify-center [container-type:size]">
        {previewUrl ? (
          <img src={previewUrl} alt={t('generationPreview')} className={STAGE_FRAME_CLASS} style={style} />
        ) : (
          <div
            className="flex flex-col items-center justify-center gap-3 overflow-hidden rounded-xl border border-dashed border-foreground/20 bg-linear-to-b from-background/90 to-muted/85 p-4 text-center shadow-lg dark:from-card/85 dark:to-background/70"
            style={style}
          >
            <div className="flex size-11 shrink-0 items-center justify-center rounded-full bg-background/90 shadow-xs ring-1 ring-foreground/10 dark:bg-muted/80">
              <ImageIcon className="size-5 text-muted-foreground" aria-hidden="true" />
            </div>
            <div className="grid max-w-full gap-0.5">
              <p className="truncate text-xs font-medium text-foreground/85">{generatingLabel}</p>
              <p className="truncate text-[11px] text-muted-foreground tabular-nums">
                {width} × {height}
              </p>
            </div>
          </div>
        )}
      </div>
    )
  } else if (shownImage) {
    stageContent = (
      <img
        src={imageUrl(shownImage.id)}
        alt={shownImage.prompt}
        decoding="async"
        className={cn(STAGE_FRAME_CLASS, 'max-h-full max-w-full object-contain')}
      />
    )
  } else if (!busy) {
    stageContent = (
      <div className="flex max-w-sm flex-col items-center gap-3 rounded-2xl border border-dashed border-border/80 bg-background/60 p-8 text-center shadow-sm backdrop-blur-sm">
        <div className="flex size-12 items-center justify-center rounded-full bg-muted">
          <Sparkles className="size-5 text-muted-foreground" />
        </div>
        <div className="grid gap-1">
          <p className="text-sm font-medium">{t('readyToGenerate')}</p>
          <p className="text-xs leading-relaxed text-muted-foreground">
            <span className="hidden desktop:inline">{t('readyHintDesktop')}</span>
            <span className="desktop:hidden">{t('readyHintMobile')}</span>
          </p>
        </div>
      </div>
    )
  }

  let info: { label: string; width: number; height: number; seed?: string | null } | null = null
  const batchProgress = promptBarProps.statusView?.batchProgress ?? null
  let activeBatchLabel = generatingLabel
  if (busy && batchProgress) {
    activeBatchLabel =
      job?.stage === 'generating'
        ? `${generatingLabel} ${batchProgress.current}/${batchProgress.total}`
        : `${generatingLabel} · ${t('batchRound', batchProgress)}`
  }
  if (isBatchGrid && gridDims) {
    let label = t('generatedCount', { count: batchImages.length })
    if (busy) {
      label = batchProgress ? activeBatchLabel : `${generatingLabel} ×${gridBatchSize}`
    }
    info = { label, width: gridDims.width, height: gridDims.height }
  } else if (generating) {
    info = { label: activeBatchLabel, ...generating.params }
  } else if (shownImage) {
    let label = t('generated')
    if (isHistory) label = t('history')
    else if (batchPosition) label = `${batchPosition.index + 1} / ${batchPosition.total}`
    info = { label, ...shownImage }
  }

  return (
    <main
      ref={mainRef}
      aria-label={t('generationStage')}
      className="canvas-grid relative flex h-full min-h-0 min-w-0 flex-1 flex-col overflow-hidden"
    >
      <div className="pointer-events-none absolute top-[max(0.75rem,env(safe-area-inset-top))] right-[max(0.75rem,env(safe-area-inset-right))] left-[max(0.75rem,env(safe-area-inset-left))] z-10 flex items-center justify-between gap-2">
        <div className="flex min-w-0 flex-1 items-center gap-1.5">
          <Button
            type="button"
            variant="secondary"
            size="icon-sm"
            aria-label={t('menu')}
            title={t('menu')}
            className={cn(ACTION_CLASS, 'pointer-events-auto desktop:hidden')}
            onClick={onOpenMobileMenu}
          >
            <Menu className="size-3.5" />
          </Button>

          {isBatchZoomed && (
            <Button
              type="button"
              variant="secondary"
              size="sm"
              className="pointer-events-auto h-9 shrink-0 gap-1 border border-border/80 px-2.5 shadow-sm desktop:h-7"
              onClick={onBackToGrid}
            >
              <ArrowLeft className="size-3.5" />
              <span className="sr-only sm:not-sr-only">{t('backToGrid')}</span>
            </Button>
          )}

          {info && (
            <div className="@container min-w-0 flex-1">
              <div className="pointer-events-auto flex w-fit max-w-full items-center gap-2 overflow-hidden rounded-full border border-border/80 bg-background/85 px-2.5 py-1 text-xs shadow-sm backdrop-blur-md sm:px-3 dark:bg-card/85">
                <span className="truncate font-medium @min-[14rem]:shrink-0">{info.label}</span>
                <span className="hidden shrink-0 text-muted-foreground tabular-nums whitespace-nowrap @sm:inline">
                  {info.width} × {info.height}
                </span>
                {info.seed != null && (
                  <span className="hidden truncate text-muted-foreground tabular-nums @min-[14rem]:inline">
                    · {t('seedValue', { seed: info.seed })}
                  </span>
                )}
              </div>
            </div>
          )}
        </div>

        <div className="pointer-events-auto flex shrink-0 items-center gap-1.5">
          {info && (
            <>
              <Button
                type="button"
                variant="secondary"
                size="sm"
                aria-label={t('params')}
                className="h-9 w-9 gap-1 border border-border/80 px-0 shadow-sm sm:w-auto sm:px-3 desktop:h-7"
                onClick={onOpenInspector}
              >
                <Info className="size-3.5" />
                <span className="sr-only sm:not-sr-only">{t('params')}</span>
              </Button>
              <a
                href={shownImage ? imageUrl(shownImage.id) : undefined}
                download={shownImage && `${shownImage.id}.png`}
                aria-label={t('downloadImage')}
                aria-disabled={!shownImage || undefined}
                title={t('downloadImage')}
                className={cn(
                  buttonVariants({ variant: 'secondary', size: 'icon-sm' }),
                  ACTION_CLASS,
                  !shownImage && 'pointer-events-none opacity-50',
                )}
              >
                <Download className="size-3.5" />
              </a>
              <Button
                type="button"
                variant="secondary"
                size="icon-sm"
                disabled={!shownImage}
                className={cn(ACTION_CLASS, 'text-destructive hover:text-destructive')}
                onClick={() => shownImage && onDelete(shownImage.id)}
                title={t('deleteImage')}
                aria-label={t('deleteImage')}
              >
                <Trash2 className="size-3.5" />
              </Button>
              <Button
                type="button"
                variant="secondary"
                size="icon-sm"
                disabled={!shownImage && !(isBatchGrid && !busy)}
                className={ACTION_CLASS}
                onClick={onClose}
                title={isHistory || isBatchZoomed ? t('closeViewerEsc') : t('closeViewer')}
                aria-label={isBatchZoomed ? t('backToGrid') : t('closeViewer')}
              >
                <X />
              </Button>
            </>
          )}

          <Button
            type="button"
            variant="secondary"
            size="sm"
            className={cn(
              'h-9 max-w-[13rem] gap-1.5 border border-border/80 px-3 shadow-sm desktop:hidden',
              isHistory && 'hidden',
            )}
            onClick={onOpenMobileSettings}
          >
            <SlidersHorizontal className="size-3.5 shrink-0" />
            <span className={cn(info && 'sr-only sm:not-sr-only')}>{t('settings')}</span>
            {!info && activeSummary && (
              <span className="truncate text-[11px] font-normal text-muted-foreground">
                · {activeSummary}
              </span>
            )}
          </Button>
        </div>
      </div>

      {inspector}

      {/* Fixed bottom safe zone clears the collapsed prompt bar; expanded prompt bar and status card may overlay the image without shifting or resizing it. */}
      <div
        onTouchStart={(e) => {
          if ((isHistory || isBatchZoomed) && e.touches.length === 1 && (window.visualViewport?.scale ?? 1) <= 1.05) {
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
          if (Math.abs(dx) > 50 && Math.abs(dx) > Math.abs(dy) * 1.5) onNavigate(dx > 0 ? -1 : 1)
        }}
        className="flex min-h-0 flex-1 items-center justify-center px-4 pt-[calc(3.5rem+env(safe-area-inset-top))] pb-[calc(4.125rem+max(0.75rem,env(safe-area-inset-bottom)))] desktop:pt-4"
      >
        {stageContent}
      </div>

      <FloatingPromptBar {...promptBarProps} />
    </main>
  )
}
