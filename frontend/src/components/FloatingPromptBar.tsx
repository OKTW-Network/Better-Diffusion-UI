import {
  Check,
  ChevronDown,
  ChevronRight,
  ChevronUp,
  Circle,
  Hourglass,
  Loader2,
  Maximize2,
  Minimize2,
  Sparkles,
  Square,
  X,
} from 'lucide-react'
import { useEffect, useRef, useState, type KeyboardEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { PromptAssistMenu } from '@/components/PromptAssist'
import { Button } from '@/components/ui/button'
import { Progress } from '@/components/ui/progress'
import { Textarea } from '@/components/ui/textarea'
import type { JobStatusView } from '@/hooks/useGenerationJob'
import {
  usePromptAssist,
  usePromptAssistSettings,
  type PromptAssist,
} from '@/hooks/usePromptAssist'
import { OVERHEAD_LABELS, stageLabel } from '@/i18n'
import { formatStageDuration } from '@/lib/generation'
import type { PromptAssistSettings } from '@/lib/promptAssist'
import { cn, isFieldHighlighted, type HighlightTarget } from '@/lib/utils'

export type PromptMode = 'collapsed' | 'default' | 'expanded'

export interface FloatingPromptBarProps {
  prompt: string
  negativePrompt: string
  onPromptChange: (v: string) => void
  onNegativePromptChange: (v: string) => void
  negativeOffReason: string | null
  /** null when the architecture cannot parse A1111 prompt syntax */
  a1111Prompt: boolean | null
  onA1111PromptChange: (on: boolean) => void
  mode: PromptMode
  onModeChange: (m: PromptMode) => void
  showNegative: boolean
  onShowNegativeChange: (open: boolean) => void
  busy: boolean
  batchTotal: number
  statusView: JobStatusView | null
  error: string | null
  onDismissError?: () => void
  onGenerate: (assistSettings: PromptAssistSettings) => void
  /** No live connection to the server: generating is off. */
  disconnected: boolean
  submitting: boolean
  cancelling: boolean
  onCancel: () => void
  highlightField: HighlightTarget
}

const isFinePointer = matchMedia('(pointer: fine)').matches

function JobStatusCard({ view }: { view: JobStatusView }) {
  const { t } = useTranslation()
  const [expanded, setExpanded] = useState(false)
  const [nowSec, setNowSec] = useState(() => Date.now() / 1000)

  const expandable = view.stages.length > 1
  const isExpanded = expanded && expandable

  useEffect(() => {
    if (!isExpanded || view.stageStartedAt == null) return
    const tick = () => setNowSec(Date.now() / 1000)
    tick()
    const id = window.setInterval(tick, 200)
    return () => window.clearInterval(id)
  }, [isExpanded, view.stageStartedAt])

  const currentIdx = view.stage ? view.stages.indexOf(view.stage) : -1
  const stageBadge =
    currentIdx >= 0 && view.stages.length > 1
      ? `${currentIdx + 1}/${view.stages.length} ${view.stageLabel}`
      : view.stageLabel
  const batchBadge = view.batchProgress
    ? t('batchRound', { current: view.batchProgress.current, total: view.batchProgress.total })
    : null
  const summaryBadge = batchBadge ?? stageBadge
  // In batch mode, omit the redundant stage badge from the single-line summary (stages remain in the expanded list).
  let summaryText = view.text
  let summaryDetail = view.detail
  if (batchBadge) {
    if (view.stage === 'queued') {
      summaryText = view.stageLabel
      summaryDetail = view.text
    } else if (view.stage === 'downloading') {
      summaryText = view.text ? `${view.stageLabel} ${view.text}` : view.stageLabel
    } else {
      summaryText = view.text ?? view.stageLabel
    }
  }
  const tooltip = [
    batchBadge,
    stageBadge,
    view.text,
    view.detail,
  ]
    .filter(Boolean)
    .join(' · ')
  const liveElapsed =
    view.stageStartedAt != null
      ? formatStageDuration(nowSec + view.clockOffset - view.stageStartedAt)
      : null

  const summaryContent = (
    <>
      <span className="shrink-0 rounded-md bg-primary/12 px-1.5 py-0.5 text-[11px] leading-tight font-semibold text-primary">
        {summaryBadge}
      </span>
      {summaryText && (
        <span className={summaryDetail ? 'shrink-0' : 'min-w-0 truncate'}>{summaryText}</span>
      )}
      {summaryDetail && (
        <span className="min-w-0 truncate text-muted-foreground">{summaryDetail}</span>
      )}
      {expandable &&
        (isExpanded ? (
          <ChevronDown className="ml-auto size-3.5 shrink-0 text-muted-foreground" />
        ) : (
          <ChevronUp className="ml-auto size-3.5 shrink-0 text-muted-foreground" />
        ))}
    </>
  )

  return (
    <div
      data-status-card
      className="pointer-events-auto relative flex w-fit max-w-[min(38rem,100%)] flex-col overflow-hidden rounded-xl border border-border/80 bg-background/90 text-xs font-medium shadow-lg backdrop-blur-xl tabular-nums dark:bg-card/90"
    >
      {isExpanded && (
        <ul className="flex flex-col gap-1 border-b border-border/60 px-3 py-2">
          {view.stages.map((s, idx) => {
            const done = currentIdx >= 0 && idx < currentIdx
            const active = idx === currentIdx
            let duration: string | null = null
            if (done && view.stageDurations[s] != null) {
              duration = formatStageDuration(view.stageDurations[s]!)
            } else if (active) {
              duration = liveElapsed
            }
            let icon = <Circle className="size-2.5 shrink-0 opacity-45" aria-hidden="true" />
            if (done) {
              icon = <Check className="size-3 shrink-0 text-emerald-500" aria-hidden="true" />
            } else if (active) {
              icon = <Loader2 className="size-3 shrink-0 animate-spin text-primary" aria-hidden="true" />
            }
            return (
              <li
                key={s}
                className={cn(
                  'flex items-center gap-2 text-[11px] leading-snug',
                  active ? 'text-foreground' : 'text-muted-foreground',
                )}
              >
                {icon}
                <span className={cn('shrink-0', active && 'font-semibold')}>
                  {stageLabel(s)}
                </span>
                {active && (view.text || view.detail) && (
                  <span className="min-w-0 truncate text-muted-foreground">
                    {[view.text, view.detail].filter(Boolean).join(' · ')}
                  </span>
                )}
                {duration && (
                  <span className="ml-auto shrink-0 pl-2 text-muted-foreground tabular-nums">
                    {duration}
                  </span>
                )}
              </li>
            )
          })}
          {OVERHEAD_LABELS.map(([k, labelKey]) => {
            const sec = view.overheadDurations[k]
            if (sec == null) return null
            return (
              <li
                key={k}
                className="flex items-center gap-2 pl-5 text-[11px] leading-snug text-muted-foreground/80"
              >
                <span className="shrink-0">{t('timingIncl', { label: t(labelKey) })}</span>
                <span className="ml-auto shrink-0 pl-2 tabular-nums">
                  {formatStageDuration(sec)}
                </span>
              </li>
            )
          })}
        </ul>
      )}
      {expandable ? (
        <button
          type="button"
          onClick={() => setExpanded((e) => !e)}
          aria-expanded={isExpanded}
          title={tooltip}
          className="flex items-center gap-1.5 px-2.5 py-1.5 text-left transition-colors hover:bg-muted/50 focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none focus-visible:ring-inset sm:gap-2 sm:px-3"
        >
          {summaryContent}
        </button>
      ) : (
        <div title={tooltip} className="flex items-center gap-1.5 px-2.5 py-1.5 sm:gap-2 sm:px-3">
          {summaryContent}
        </div>
      )}
      {view.progress !== null && (
        <Progress
          aria-label={t('generationProgress')}
          value={view.progress}
          className="absolute inset-x-0 bottom-0 *:data-[slot=progress-track]:h-0.5 *:data-[slot=progress-track]:rounded-none"
        />
      )}
    </div>
  )
}

export function FloatingPromptBar({
  prompt,
  negativePrompt,
  onPromptChange,
  onNegativePromptChange,
  negativeOffReason,
  a1111Prompt,
  onA1111PromptChange,
  mode,
  onModeChange,
  showNegative,
  onShowNegativeChange,
  busy,
  batchTotal,
  statusView,
  error,
  onDismissError,
  onGenerate,
  disconnected,
  submitting,
  cancelling,
  onCancel,
  highlightField,
}: FloatingPromptBarProps) {
  const { t } = useTranslation()
  const promptRef = useRef<HTMLTextAreaElement>(null)
  const assistSettings = usePromptAssistSettings()
  const promptAssist = usePromptAssist(assistSettings, a1111Prompt === true)
  const negativeAssist = usePromptAssist(assistSettings, a1111Prompt === true)

  const restoreAndFocus = () => {
    onModeChange('default')
    requestAnimationFrame(() => {
      promptRef.current?.focus()
    })
  }

  const handleKeyDown = (
    e: KeyboardEvent<HTMLTextAreaElement>,
    assist: PromptAssist,
  ) => {
    if (assist.onKeyDown(e)) return
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault()
      if (busy || submitting || disconnected) return
      assist.tidy(e.currentTarget)
      onGenerate(assistSettings.settings)
    }
  }

  let actionLabel = batchTotal > 1 ? t('generateCount', { count: batchTotal }) : t('generate')
  let actionIcon = <Sparkles className="size-4" />
  if (cancelling) {
    actionLabel = t('cancelling')
    actionIcon = <Hourglass className="size-3.5" />
  } else if (busy) {
    actionLabel = t('cancel')
    actionIcon = <Square className="size-3.5 fill-current" />
  } else if (submitting) {
    actionLabel = t('starting')
    actionIcon = <Hourglass className="size-3.5" />
  }

  const renderActionButton = (inline: boolean) => (
    <Button
      type="button"
      variant={busy ? 'destructive' : 'default'}
      onClick={busy ? onCancel : () => onGenerate(assistSettings.settings)}
      disabled={cancelling || submitting || (!busy && disconnected)}
      aria-label={actionLabel}
      className={cn(
        'shrink-0 gap-1.5',
        inline
          ? 'h-9 rounded-xl px-3.5 text-sm shadow-md sm:hidden'
          : 'h-11 rounded-2xl px-3.5 shadow-xl sm:px-4',
        busy &&
          'bg-destructive text-white hover:bg-destructive/90 dark:bg-destructive dark:hover:bg-destructive/90',
      )}
    >
      {actionIcon}
      <span className={inline ? undefined : 'hidden sm:inline'}>{actionLabel}</span>
    </Button>
  )

  const statusCard = busy && statusView && <JobStatusCard view={statusView} />

  const negativeInUse = !negativeOffReason && negativePrompt.trim().length > 0
  const negativeLabel = negativeOffReason
    ? `${t('negativePrompt')}${t('paren', { text: negativeOffReason })}`
    : t('negativePrompt')
  const promptHighlighted = isFieldHighlighted(highlightField, 'prompt')
  const negativeHighlighted = isFieldHighlighted(highlightField, 'negative_prompt')

  return (
    <div data-prompt-bar className="pointer-events-none absolute right-[max(0.75rem,env(safe-area-inset-right))] bottom-[max(0.75rem,env(safe-area-inset-bottom))] left-[max(0.75rem,env(safe-area-inset-left))] z-20 flex flex-col items-center gap-2 desktop:inset-x-4 desktop:bottom-4">
      {error && (
        <div
          role="alert"
          className="pointer-events-auto flex max-w-[38rem] items-center gap-2 rounded-xl border border-destructive/30 bg-destructive/95 px-3 py-1.5 text-xs text-white shadow-lg backdrop-blur-md"
        >
          <span className="min-w-0 flex-1 break-words">{error}</span>
          {onDismissError && (
            <button
              type="button"
              onClick={onDismissError}
              aria-label={t('dismissError')}
              className="rounded p-0.5 opacity-80 transition-opacity hover:opacity-100"
            >
              <X className="size-3.5" />
            </button>
          )}
        </div>
      )}
      {statusCard}

      <div
        className={cn(
          'grid w-full sm:grid-cols-[minmax(0,1fr)_minmax(0,38rem)_minmax(max-content,1fr)]',
          mode === 'collapsed'
            ? 'grid-cols-[minmax(0,1fr)_auto] items-center'
            : 'grid-cols-1 items-end',
        )}
      >
        <div aria-hidden="true" className="hidden sm:block" />
        <div className="relative min-w-0">
          {mode !== 'collapsed' && (promptAssist.popup || negativeAssist.popup)}
          {mode === 'collapsed' ? (
            <div className="pointer-events-auto relative flex w-full min-w-0 items-center gap-2 overflow-hidden rounded-2xl border border-border/80 bg-background/90 p-2 shadow-xl backdrop-blur-xl dark:bg-card/90">
              <Button
                type="button"
                variant="ghost"
                size="icon-sm"
                onClick={restoreAndFocus}
                title={t('expandPromptInput')}
                aria-label={t('expandPromptInput')}
                className="size-9 shrink-0 desktop:size-7"
              >
                <ChevronUp />
              </Button>

              <button
                type="button"
                onClick={restoreAndFocus}
                className="flex min-h-9 min-w-0 flex-1 items-center gap-2 rounded-lg px-2 text-left transition-colors hover:bg-muted/60 focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none desktop:h-7 desktop:min-h-0"
                title={t('clickToEdit')}
              >
                <span className="min-w-0 flex-1 truncate text-sm">
                  {prompt.trim() ? (
                    prompt
                  ) : (
                    <span className="text-muted-foreground">{t('enterPromptHint')}</span>
                  )}
                </span>
                {negativeInUse && (
                  <span className="shrink-0 rounded-full bg-muted px-2 py-0.5 text-[10px] text-muted-foreground">
                    {t('negShort')}
                  </span>
                )}
              </button>
            </div>
          ) : (
            <div className="pointer-events-auto @container relative flex w-full min-w-0 flex-col gap-2 overflow-hidden rounded-2xl border border-border/80 bg-background/90 px-3 pt-2 pb-3 shadow-2xl backdrop-blur-xl transition-[box-shadow,background-color] duration-200 dark:bg-card/90">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs leading-none font-medium text-muted-foreground">
                  {t('prompt')}
                </span>

                <div className="-mr-1 flex shrink-0 items-center gap-1">
                  <PromptAssistMenu
                    {...assistSettings}
                    a1111Prompt={a1111Prompt}
                    onA1111PromptChange={onA1111PromptChange}
                  />
                  <Button
                    type="button"
                    variant="ghost"
                    size="xs"
                    onClick={() => onModeChange(mode === 'expanded' ? 'default' : 'expanded')}
                    title={mode === 'expanded' ? t('restoreHeight') : t('expandUpward')}
                    aria-label={mode === 'expanded' ? t('restoreHeight') : t('expandUpward')}
                    className="h-8 gap-1 px-2 text-muted-foreground hover:text-foreground desktop:h-6 desktop:px-1.5"
                  >
                    {mode === 'expanded' ? (
                      <>
                        <Minimize2 className="size-3" />
                        <span className="hidden @[24rem]:inline">{t('default')}</span>
                      </>
                    ) : (
                      <>
                        <Maximize2 className="size-3" />
                        <span className="hidden @[24rem]:inline">{t('expand')}</span>
                      </>
                    )}
                  </Button>

                  <Button
                    type="button"
                    variant="ghost"
                    size="xs"
                    onClick={() => onModeChange('collapsed')}
                    title={t('collapsePreview')}
                    aria-label={t('collapsePromptInput')}
                    className="h-8 gap-1 px-2 text-muted-foreground hover:text-foreground desktop:h-6 desktop:px-1.5"
                  >
                    <ChevronDown className="size-3" />
                    <span className="hidden @[24rem]:inline">{t('collapse')}</span>
                  </Button>
                </div>
              </div>

              <Textarea
                ref={promptRef}
                aria-label={t('prompt')}
                placeholder={
                  isFinePointer
                    ? `${t('promptPlaceholder')}${t('paren', { text: 'Ctrl + Enter' })}`
                    : t('promptPlaceholder')
                }
                value={prompt}
                onChange={(e) => onPromptChange(e.target.value)}
                onKeyDown={(e) => handleKeyDown(e, promptAssist)}
                {...promptAssist.textareaProps}
                className={cn(
                  'thin-scrollbar resize-none overflow-y-auto transition-[min-height,max-height,color,border-color,box-shadow]',
                  mode === 'default'
                    ? 'max-h-36 min-h-[5rem] desktop:max-h-28 desktop:min-h-[4.25rem]'
                    : 'max-h-[40dvh] min-h-[min(11rem,40dvh)] desktop:max-h-[45dvh] desktop:min-h-[min(14rem,45dvh)]',
                  promptHighlighted && 'ring-2 ring-primary/70',
                )}
              />

              <div className="flex flex-col gap-1.5">
                <div className="flex items-center justify-between gap-2">
                  <button
                    type="button"
                    onClick={() => onShowNegativeChange(!showNegative)}
                    aria-expanded={showNegative}
                    className={cn(
                      'inline-flex w-fit items-center gap-1 rounded text-xs font-medium text-muted-foreground transition-colors hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none desktop:min-h-0 desktop:py-0 desktop:text-[11px]',
                      showNegative ? 'min-h-8 py-1' : 'min-h-9 py-1',
                    )}
                  >
                    {showNegative ? (
                      <ChevronDown className="size-3.5" />
                    ) : (
                      <ChevronRight className="size-3.5" />
                    )}
                    <span className="text-left">{negativeLabel}</span>
                    {!showNegative && negativeInUse && (
                      <span className="size-1.5 rounded-full bg-primary" />
                    )}
                  </button>
                  {!showNegative && renderActionButton(true)}
                </div>

                {showNegative && (
                  <>
                    <Textarea
                      aria-label={negativeLabel}
                      placeholder={t('negativePlaceholder')}
                      disabled={negativeOffReason != null}
                      value={negativePrompt}
                      onChange={(e) => onNegativePromptChange(e.target.value)}
                      onKeyDown={(e) => handleKeyDown(e, negativeAssist)}
                      {...negativeAssist.textareaProps}
                      className={cn(
                        'thin-scrollbar resize-none overflow-y-auto transition-[min-height,max-height,color,border-color,box-shadow]',
                        mode === 'default'
                          ? 'max-h-20 min-h-[2.75rem]'
                          : 'max-h-[20dvh] min-h-[min(5rem,20dvh)]',
                        negativeHighlighted && 'ring-2 ring-primary/70',
                      )}
                    />
                    <div className="flex justify-end sm:hidden">{renderActionButton(true)}</div>
                  </>
                )}
              </div>
            </div>
          )}
        </div>

        <div
          className={cn(
            'pointer-events-auto justify-self-start pl-2 sm:pl-2.5',
            mode !== 'collapsed' && 'hidden sm:block',
          )}
        >
          {renderActionButton(false)}
        </div>
      </div>
    </div>
  )
}
