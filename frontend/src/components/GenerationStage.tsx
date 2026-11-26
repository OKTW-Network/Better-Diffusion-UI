import { History, SlidersHorizontal, Sparkles, Square } from 'lucide-react'
import { imageUrl, type ImageMeta, type Job } from '@/api/client'
import { FloatingPromptBar } from '@/components/FloatingPromptBar'
import { Button } from '@/components/ui/button'
import { Progress } from '@/components/ui/progress'
import { cn } from '@/lib/utils'
import type { FloatingPromptBarProps } from '@/types'

interface GenerationStageProps {
  currentImage: ImageMeta | null
  isSplit: boolean
  busy: boolean
  job: Job | null
  progress: number
  statusText: string | null
  promptBarProps: FloatingPromptBarProps
  onOpenMobileHistory: () => void
  onOpenMobileSettings: () => void
}

export function GenerationStage({
  currentImage,
  isSplit,
  busy,
  job,
  progress,
  statusText,
  promptBarProps,
  onOpenMobileHistory,
  onOpenMobileSettings,
}: GenerationStageProps) {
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
        {currentImage ? (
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

      {busy && job && (
        <div className="pointer-events-none absolute inset-0 z-10 flex items-center justify-center px-4 pt-4 pb-28 sm:pb-32">
          <div className="pointer-events-auto flex w-72 flex-col gap-3 rounded-2xl border border-border/80 bg-background/90 p-5 shadow-xl backdrop-blur-md dark:bg-card/90">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-medium">{statusText}</span>
              <span className="text-xs text-muted-foreground tabular-nums">
                {Math.round(progress)}%
              </span>
            </div>
            <Progress value={progress} />
            <Button
              type="button"
              variant="outline"
              size="sm"
              className="gap-1.5 self-end"
              onClick={promptBarProps.onCancel}
            >
              <Square className="size-3 fill-current" />
              Cancel
            </Button>
          </div>
        </div>
      )}

      <FloatingPromptBar {...promptBarProps} />
    </main>
  )
}
