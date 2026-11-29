import {
  ChevronDown,
  ChevronRight,
  ChevronUp,
  Maximize2,
  Minimize2,
  Sparkles,
  Square,
  X,
} from 'lucide-react'
import { useRef, type KeyboardEvent } from 'react'
import { Button } from '@/components/ui/button'
import { Textarea } from '@/components/ui/textarea'
import { cn } from '@/lib/utils'
import type { FloatingPromptBarProps } from '@/types'

export function FloatingPromptBar({
  prompt,
  negativePrompt,
  onPromptChange,
  onNegativePromptChange,
  mode,
  onModeChange,
  showNegative,
  onShowNegativeChange,
  busy,
  progress,
  statusText,
  error,
  onDismissError,
  onGenerate,
  onCancel,
  highlightField,
}: FloatingPromptBarProps) {
  const promptRef = useRef<HTMLTextAreaElement>(null)

  const restoreAndFocus = () => {
    onModeChange('default')
    requestAnimationFrame(() => {
      promptRef.current?.focus()
    })
  }

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault()
      if (!busy) onGenerate()
    }
  }

  const actionButton = busy ? (
    <Button
      type="button"
      variant="destructive"
      onClick={onCancel}
      aria-label="Cancel"
      className="h-11 shrink-0 gap-1.5 rounded-2xl bg-destructive px-3.5 text-white shadow-xl hover:bg-destructive/90 sm:px-4 dark:bg-destructive dark:hover:bg-destructive/90"
    >
      <Square className="size-3.5 fill-current" />
      <span className="hidden sm:inline">Cancel</span>
    </Button>
  ) : (
    <Button
      type="button"
      onClick={onGenerate}
      aria-label="Generate"
      className="h-11 shrink-0 gap-1.5 rounded-2xl px-3.5 shadow-xl sm:px-4"
    >
      <Sparkles className="size-4" />
      <span className="hidden sm:inline">Generate</span>
    </Button>
  )

  const hasNegativeContent = negativePrompt.trim().length > 0
  const promptHighlighted = highlightField === 'prompt' || highlightField === 'all'
  const negativeHighlighted =
    highlightField === 'negative_prompt' || highlightField === 'all'

  return (
    <div className="pointer-events-none absolute inset-x-4 bottom-4 z-20 flex flex-col items-center gap-2">
      {error && (
        <div
          role="alert"
          className="pointer-events-auto flex max-w-[38rem] items-center gap-2 rounded-xl border border-destructive/30 bg-destructive/95 px-3 py-1.5 text-xs text-white shadow-lg backdrop-blur-md"
        >
          <span className="min-w-0 flex-1 break-words">{error}</span>
          <button
            type="button"
            onClick={onDismissError}
            aria-label="Dismiss error"
            className="rounded p-0.5 opacity-80 transition-opacity hover:opacity-100"
          >
            <X className="size-3.5" />
          </button>
        </div>
      )}

      <div
        className={cn(
          'grid w-full grid-cols-[minmax(0,1fr)_auto] sm:grid-cols-[minmax(0,1fr)_minmax(0,38rem)_minmax(max-content,1fr)]',
          mode === 'collapsed' ? 'items-center' : 'items-end',
        )}
      >
        <div aria-hidden="true" className="hidden sm:block" />
        {mode === 'collapsed' ? (
          <div className="pointer-events-auto relative flex w-full min-w-0 items-center gap-2 overflow-hidden rounded-2xl border border-border/80 bg-background/90 p-2 shadow-xl backdrop-blur-xl dark:bg-card/90">
            {busy && (
              <div className="absolute inset-x-0 top-0 h-0.5 bg-muted">
                <div
                  className="h-full bg-primary transition-all duration-200"
                  style={{ width: `${Math.min(100, Math.max(0, progress))}%` }}
                />
              </div>
            )}

            <Button
              type="button"
              variant="ghost"
              size="icon-sm"
              onClick={restoreAndFocus}
              title="Expand prompt input"
              aria-label="Expand prompt input"
              className="shrink-0"
            >
              <ChevronUp />
            </Button>

            <button
              type="button"
              onClick={restoreAndFocus}
              className="flex h-7 min-w-0 flex-1 items-center gap-2 rounded-lg px-2 text-left transition-colors hover:bg-muted/60 focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
              title="Click to edit prompt"
            >
              <span className="min-w-0 flex-1 truncate text-sm">
                {prompt.trim() ? (
                  prompt
                ) : (
                  <span className="text-muted-foreground">Enter a prompt to generate…</span>
                )}
              </span>
              {hasNegativeContent && (
                <span className="shrink-0 rounded-full bg-muted px-2 py-0.5 text-[10px] text-muted-foreground">
                  Neg
                </span>
              )}
              {busy && statusText && (
                <span className="shrink-0 text-[11px] text-muted-foreground tabular-nums">
                  {statusText}
                </span>
              )}
            </button>
          </div>
        ) : (
          <div className="pointer-events-auto relative flex w-full min-w-0 flex-col gap-2 overflow-hidden rounded-2xl border border-border/80 bg-background/90 px-3 pt-2 pb-3 shadow-2xl backdrop-blur-xl transition-all duration-200 dark:bg-card/90">
            {busy && (
              <div className="absolute inset-x-0 top-0 h-0.5 bg-muted">
                <div
                  className="h-full bg-primary transition-all duration-200"
                  style={{ width: `${Math.min(100, Math.max(0, progress))}%` }}
                />
              </div>
            )}

            <div className="flex items-center justify-between gap-2">
              <div className="flex min-w-0 items-center gap-2">
                <span className="text-xs leading-none font-medium text-muted-foreground">
                  Prompt
                </span>
                {busy && statusText && (
                  <span className="min-w-0 truncate text-[11px] text-muted-foreground tabular-nums">
                    {statusText}
                  </span>
                )}
              </div>

              <div className="-mr-1 flex shrink-0 items-center gap-1">
                <Button
                  type="button"
                  variant="ghost"
                  size="xs"
                  onClick={() => onModeChange(mode === 'expanded' ? 'default' : 'expanded')}
                  title={mode === 'expanded' ? 'Restore default height' : 'Expand upward'}
                  className="h-5 gap-1 px-1.5 text-muted-foreground hover:text-foreground"
                >
                  {mode === 'expanded' ? (
                    <>
                      <Minimize2 className="size-3" />
                      <span className="hidden sm:inline">Default</span>
                    </>
                  ) : (
                    <>
                      <Maximize2 className="size-3" />
                      <span className="hidden sm:inline">Expand</span>
                    </>
                  )}
                </Button>

                <Button
                  type="button"
                  variant="ghost"
                  size="xs"
                  onClick={() => onModeChange('collapsed')}
                  title="Collapse to single-line preview"
                  className="h-5 gap-1 px-1.5 text-muted-foreground hover:text-foreground"
                >
                  <ChevronDown className="size-3.5" />
                  <span className="hidden sm:inline">Collapse</span>
                </Button>
              </div>
            </div>

            <Textarea
              ref={promptRef}
              aria-label="Prompt"
              placeholder="Describe the image you want to generate… (Ctrl + Enter)"
              value={prompt}
              onChange={(e) => onPromptChange(e.target.value)}
              onKeyDown={handleKeyDown}
              className={cn(
                'thin-scrollbar resize-none overflow-y-auto transition-all',
                mode === 'default'
                  ? 'max-h-40 min-h-[6rem] sm:max-h-28 sm:min-h-[4.25rem]'
                  : 'max-h-[45dvh] min-h-[14rem]',
                promptHighlighted && 'ring-2 ring-primary/70',
              )}
            />

            <div className="flex flex-col gap-1.5">
              <button
                type="button"
                onClick={() => onShowNegativeChange(!showNegative)}
                aria-expanded={showNegative}
                className="inline-flex w-fit items-center gap-1 rounded text-[11px] font-medium text-muted-foreground transition-colors hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
              >
                {showNegative ? (
                  <ChevronDown className="size-3.5" />
                ) : (
                  <ChevronRight className="size-3.5" />
                )}
                <span>Negative Prompt</span>
                {!showNegative && hasNegativeContent && (
                  <span className="size-1.5 rounded-full bg-primary" />
                )}
              </button>

              {showNegative && (
                <Textarea
                  aria-label="Negative prompt"
                  placeholder="Elements to avoid…"
                  value={negativePrompt}
                  onChange={(e) => onNegativePromptChange(e.target.value)}
                  onKeyDown={handleKeyDown}
                  className={cn(
                    'thin-scrollbar resize-none overflow-y-auto text-xs transition-all',
                    mode === 'default'
                      ? 'max-h-20 min-h-[2.75rem]'
                      : 'max-h-[20dvh] min-h-[5rem]',
                    negativeHighlighted && 'ring-2 ring-primary/70',
                  )}
                />
              )}
            </div>
          </div>
        )}

        <div className="pointer-events-auto justify-self-start pl-2 sm:pl-2.5">{actionButton}</div>
      </div>
    </div>
  )
}
