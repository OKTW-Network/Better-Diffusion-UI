import { History, SlidersHorizontal, Sparkles } from 'lucide-react'
import { imageUrl, type ImageMeta, type Job } from '@/api/client'
import { FloatingPromptBar } from '@/components/FloatingPromptBar'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'
import type { FloatingPromptBarProps } from '@/types'

interface GenerationStageProps {
  currentImage: ImageMeta | null
  isSplit: boolean
  busy: boolean
  job: Job | null
  promptBarProps: FloatingPromptBarProps
  onOpenMobileHistory: () => void
  onOpenMobileSettings: () => void
}

export function GenerationStage({
  currentImage,
  isSplit,
  busy,
  job,
  promptBarProps,
  onOpenMobileHistory,
  onOpenMobileSettings,
}: GenerationStageProps) {
  const preview = busy ? job?.preview : null
  return (
    <main
      aria-label="Image generation stage"
      className="canvas-grid relative flex h-full min-h-0 min-w-0 flex-1 flex-col overflow-hidden"
    >
      <div className="pointer-events-none absolute inset-x-3 top-3 z-10 flex items-center justify-between gap-2">
        <div className="pointer-events-auto flex items-center gap-1.5">
          {!isSplit && (
            <Button
              type="button"
              variant="secondary"
              size="sm"
              className="gap-1.5 border border-border/80 shadow-sm md:hidden"
              onClick={onOpenMobileHistory}
            >
              <History className="size-3.5" />
              <span>History</span>
            </Button>
          )}

          {currentImage && (
            <div className="flex items-center gap-2 rounded-full border border-border/80 bg-background/85 px-3 py-1 text-xs shadow-sm backdrop-blur-md dark:bg-card/85">
              <span className="font-medium">{isSplit ? 'Current' : 'Generated'}</span>
              <span className="text-muted-foreground tabular-nums">
                {currentImage.width}×{currentImage.height}
              </span>
              <span className="hidden text-muted-foreground tabular-nums sm:inline">
                · Seed {currentImage.seed}
              </span>
            </div>
          )}
        </div>

        <div className="pointer-events-auto flex items-center gap-1.5 md:hidden">
          <Button
            type="button"
            variant="secondary"
            size="sm"
            className="gap-1.5 border border-border/80 shadow-sm"
            onClick={onOpenMobileSettings}
          >
            <SlidersHorizontal className="size-3.5" />
            <span>Settings</span>
          </Button>
        </div>
      </div>

      <div className="flex min-h-0 flex-1 items-center justify-center px-4 pt-4 pb-28 sm:pb-32">
        {preview && job ? (
          // the preview is at most 512px, so size its box like the final image (natural size, fit to the stage)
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
        ) : currentImage ? (
          <img
            src={imageUrl(currentImage.id)}
            alt={currentImage.prompt}
            className={cn(
              'max-h-full max-w-full rounded-xl object-contain shadow-lg transition-opacity duration-200',
              busy && 'opacity-40',
            )}
          />
        ) : (
          !busy && (
            <div className="flex max-w-sm flex-col items-center gap-3 rounded-2xl border border-dashed border-border/80 bg-background/60 p-8 text-center shadow-sm backdrop-blur-sm">
              <div className="flex size-12 items-center justify-center rounded-full bg-muted">
                <Sparkles className="size-5 text-muted-foreground" />
              </div>
              <div className="grid gap-1">
                <p className="text-sm font-medium">Ready to generate</p>
                <p className="text-xs leading-relaxed text-muted-foreground">
                  Enter a prompt below and adjust model, dimensions, and inference settings on the right.
                </p>
              </div>
            </div>
          )
        )}
      </div>

      <FloatingPromptBar {...promptBarProps} />
    </main>
  )
}
