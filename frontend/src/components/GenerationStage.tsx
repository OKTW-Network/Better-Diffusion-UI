import { Download, History, SlidersHorizontal, Sparkles } from 'lucide-react'
import type { ReactNode } from 'react'
import { imageUrl, type ImageMeta, type Job } from '@/api/client'
import { FloatingPromptBar } from '@/components/FloatingPromptBar'
import { Button, buttonVariants } from '@/components/ui/button'
import { cn } from '@/lib/utils'
import type { FloatingPromptBarProps } from '@/types'

interface GenerationStageProps {
  currentImage: ImageMeta | null
  isSplit: boolean
  busy: boolean
  job: Job | null
  activeSummary?: string
  promptBarProps: FloatingPromptBarProps
  onOpenMobileHistory: () => void
  onOpenMobileSettings: () => void
  className?: string
}

export function GenerationStage({
  currentImage,
  isSplit,
  busy,
  job,
  activeSummary,
  promptBarProps,
  onOpenMobileHistory,
  onOpenMobileSettings,
  className,
}: GenerationStageProps) {
  const preview = busy ? job?.preview : null
  let stageContent: ReactNode = null
  if (preview && job) {
    // the preview is at most 512px, so size its box like the final image (natural size, fit to the stage)
    stageContent = (
      <div className="flex size-full items-center justify-center [container-type:size]">
        <img
          src={preview}
          alt="Generation preview"
          className="rounded-xl shadow-lg"
          style={{
            width: `min(${job.params.width}px, 100cqw, 100cqh * ${job.params.width} / ${job.params.height})`,
            aspectRatio: `${job.params.width} / ${job.params.height}`,
          }}
        />
      </div>
    )
  } else if (currentImage) {
    stageContent = (
      <img
        src={imageUrl(currentImage.id)}
        alt={currentImage.prompt}
        className={cn(
          'max-h-full max-w-full rounded-xl object-contain shadow-lg transition-opacity duration-200',
          busy && 'opacity-40',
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
          <p className="text-sm font-medium">Ready to generate</p>
          <p className="text-xs leading-relaxed text-muted-foreground">
            <span className="hidden desktop:inline">
              Enter a prompt below and adjust model, dimensions, and inference settings on the
              right.
            </span>
            <span className="desktop:hidden">
              Enter a prompt below and tap Settings above to adjust model, dimensions, and inference
              options.
            </span>
          </p>
        </div>
      </div>
    )
  }

  return (
    <main
      aria-label="Image generation stage"
      className={cn(
        'canvas-grid relative flex h-full min-h-0 min-w-0 flex-1 flex-col overflow-hidden',
        className,
      )}
    >
      <div className="pointer-events-none absolute top-[max(0.75rem,env(safe-area-inset-top))] right-[max(0.75rem,env(safe-area-inset-right))] left-[max(0.75rem,env(safe-area-inset-left))] z-10 flex items-center justify-between gap-2">
        <div className="pointer-events-auto flex min-w-0 items-center gap-1.5">
          {!isSplit && (
            <Button
              type="button"
              variant="secondary"
              size="sm"
              aria-label="History"
              className="h-9 gap-1.5 border border-border/80 px-3 shadow-sm desktop:hidden"
              onClick={onOpenMobileHistory}
            >
              <History className="size-3.5" />
              <span className={cn(currentImage && 'hidden sm:inline')}>History</span>
            </Button>
          )}

          {currentImage && (
            <>
              <div className="flex min-w-0 items-center gap-2 rounded-full border border-border/80 bg-background/85 px-3 py-1 text-xs shadow-sm backdrop-blur-md dark:bg-card/85">
                <span className="font-medium">{isSplit ? 'Current' : 'Generated'}</span>
                <span className="text-muted-foreground tabular-nums">
                  {currentImage.width}×{currentImage.height}
                </span>
                <span className="hidden text-muted-foreground tabular-nums sm:inline">
                  · Seed {currentImage.seed}
                </span>
              </div>
              <a
                href={imageUrl(currentImage.id)}
                download={`${currentImage.id}.png`}
                aria-label="Download image"
                title="Download image"
                className={cn(
                  buttonVariants({ variant: 'secondary', size: 'icon-sm' }),
                  'size-9 border border-border/80 shadow-sm desktop:size-7',
                )}
              >
                <Download className="size-3.5" />
              </a>
            </>
          )}
        </div>

        <div className="pointer-events-auto flex shrink-0 items-center gap-1.5 desktop:hidden">
          <Button
            type="button"
            variant="secondary"
            size="sm"
            className="h-9 max-w-[13rem] gap-1.5 border border-border/80 px-3 shadow-sm"
            onClick={onOpenMobileSettings}
          >
            <SlidersHorizontal className="size-3.5 shrink-0" />
            <span>Settings</span>
            {!currentImage && activeSummary && (
              <span className="truncate text-[11px] font-normal text-muted-foreground">
                · {activeSummary}
              </span>
            )}
          </Button>
        </div>
      </div>

      <div className="flex min-h-0 flex-1 items-center justify-center px-4 pt-[calc(3.5rem+env(safe-area-inset-top))] pb-[calc(5.5rem+env(safe-area-inset-bottom))] desktop:pt-4 desktop:pb-32">
        {stageContent}
      </div>

      <FloatingPromptBar {...promptBarProps} />
    </main>
  )
}
