import { Download, Info, Menu, SlidersHorizontal, Sparkles, Trash2, X } from 'lucide-react'
import { useLayoutEffect, useRef, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { imageUrl, type ImageMeta, type Job } from '@/api/client'
import { FloatingPromptBar } from '@/components/FloatingPromptBar'
import { Button, buttonVariants } from '@/components/ui/button'
import { cn } from '@/lib/utils'
import type { FloatingPromptBarProps } from '@/types'

const ACTION_CLASS = 'size-9 border border-border/80 shadow-sm desktop:size-7'

interface GenerationStageProps {
  image: ImageMeta | null
  isHistory: boolean
  busy: boolean
  job: Job | null
  activeSummary?: string
  promptBarProps: FloatingPromptBarProps
  inspector?: ReactNode
  onClose: () => void
  onDelete: (id: string) => void
  onNavigate: (delta: -1 | 1) => void
  onOpenInspector: () => void
  onOpenMobileMenu: () => void
  onOpenMobileSettings: () => void
}

export function GenerationStage({
  image,
  isHistory,
  busy,
  job,
  activeSummary,
  promptBarProps,
  inspector,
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
  const preview = busy && !isHistory ? job?.preview : null
  const actionsDisabled = busy && !isHistory

  let stageContent: ReactNode = null
  if (preview && job) {
    // the preview is at most 512px, so size its box like the final image (natural size, fit to the stage)
    stageContent = (
      <div className="flex size-full items-center justify-center [container-type:size]">
        <img
          src={preview}
          alt={t('generationPreview')}
          className="rounded-xl shadow-lg"
          style={{
            width: `min(${job.params.width}px, 100cqw, 100cqh * ${job.params.width} / ${job.params.height})`,
            aspectRatio: `${job.params.width} / ${job.params.height}`,
          }}
        />
      </div>
    )
  } else if (image) {
    stageContent = (
      <img
        src={imageUrl(image.id)}
        alt={image.prompt}
        decoding="async"
        className={cn(
          'max-h-full max-w-full rounded-xl object-contain shadow-lg transition-opacity duration-200',
          actionsDisabled && 'opacity-40',
        )}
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

  const info =
    preview && job
      ? { label: t('generating'), width: job.params.width, height: job.params.height, seed: job.params.seed }
      : image && { label: isHistory ? t('history') : t('generated'), ...image }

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

          {info && (
            <div className="@container min-w-0 flex-1">
              <div className="pointer-events-auto flex w-fit max-w-full items-center gap-2 overflow-hidden rounded-full border border-border/80 bg-background/85 px-3 py-1 text-xs shadow-sm backdrop-blur-md dark:bg-card/85">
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
          {image && (
            <>
              {isHistory && (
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
              )}
              <a
                href={actionsDisabled ? undefined : imageUrl(image.id)}
                download={`${image.id}.png`}
                aria-label={t('downloadImage')}
                aria-disabled={actionsDisabled || undefined}
                title={t('downloadImage')}
                className={cn(
                  buttonVariants({ variant: 'secondary', size: 'icon-sm' }),
                  ACTION_CLASS,
                  actionsDisabled && 'pointer-events-none opacity-50',
                )}
              >
                <Download className="size-3.5" />
              </a>
              <Button
                type="button"
                variant="secondary"
                size="icon-sm"
                disabled={actionsDisabled}
                className={cn(ACTION_CLASS, 'text-destructive hover:text-destructive')}
                onClick={() => onDelete(image.id)}
                title={t('deleteImage')}
                aria-label={t('deleteImage')}
              >
                <Trash2 className="size-3.5" />
              </Button>
              <Button
                type="button"
                variant="secondary"
                size="icon-sm"
                disabled={actionsDisabled}
                className={ACTION_CLASS}
                onClick={onClose}
                title={isHistory ? t('closeViewerEsc') : t('closeViewer')}
                aria-label={t('closeViewer')}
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
            <span className={cn(image && 'sr-only sm:not-sr-only')}>{t('settings')}</span>
            {!image && activeSummary && (
              <span className="truncate text-[11px] font-normal text-muted-foreground">
                · {activeSummary}
              </span>
            )}
          </Button>
        </div>
      </div>

      {inspector}

      <div
        onTouchStart={(e) => {
          if (isHistory && e.touches.length === 1 && (window.visualViewport?.scale ?? 1) <= 1.05) {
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
