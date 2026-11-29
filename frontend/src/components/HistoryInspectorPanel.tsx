import { ArrowRightToLine, Check, SlidersHorizontal, X } from 'lucide-react'
import type { ReactNode } from 'react'
import type { GenerateParams, ImageMeta } from '@/api/client'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'

interface HistoryInspectorPanelProps {
  image: ImageMeta
  recentlyApplied: string | null
  applicableSampler?: string | null
  onApplyField: <K extends keyof GenerateParams>(
    key: K,
    value: GenerateParams[K],
    feedbackKey?: string,
  ) => void
  onApplyModel: (image: ImageMeta) => void
  onApplySize: (width: number, height: number) => void
  onApplyAll: (image: ImageMeta) => void
  onClose?: () => void
  className?: string
}

interface ParamCardProps {
  label: string
  applied: boolean
  onApply: () => void
  children: ReactNode
}

function ParamCard({ label, applied, onApply, children }: ParamCardProps) {
  return (
    <div className="flex flex-col gap-1.5 rounded-lg border border-border/70 bg-background/70 p-2.5">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] font-medium text-muted-foreground">{label}</span>
        <Button
          type="button"
          variant={applied ? 'secondary' : 'outline'}
          size="xs"
          onClick={onApply}
          className={cn(
            'h-8 shrink-0 gap-1 px-2.5 desktop:h-6 desktop:px-2',
            applied && 'border-emerald-500/40 text-emerald-600 dark:text-emerald-400',
          )}
        >
          {applied ? (
            <>
              <Check className="size-3" />
              Applied
            </>
          ) : (
            <>
              <ArrowRightToLine className="size-3" />
              Apply
            </>
          )}
        </Button>
      </div>
      <div>{children}</div>
    </div>
  )
}

export function HistoryInspectorPanel({
  image,
  recentlyApplied,
  applicableSampler = null,
  onApplyField,
  onApplyModel,
  onApplySize,
  onApplyAll,
  onClose,
  className,
}: HistoryInspectorPanelProps) {
  const isApplied = (key: string) => recentlyApplied === key || recentlyApplied === 'all'
  const componentEntries = Object.entries(image.components)

  return (
    <aside
      aria-label="Past image generation parameters"
      className={cn(
        'flex h-full min-h-0 w-64 shrink-0 flex-col border-r bg-card/60 xl:w-72',
        className,
      )}
    >
      <div className="flex shrink-0 items-center justify-between gap-2 border-b px-3 py-2.5">
        <div className="flex items-center gap-1.5">
          <SlidersHorizontal className="size-4 text-muted-foreground" />
          <h2 className="text-sm font-medium">Parameters</h2>
        </div>
        {onClose && (
          <div className="flex items-center gap-1">
            <Button
              type="button"
              variant="ghost"
              size="icon-sm"
              onClick={onClose}
              title="Close panel"
              aria-label="Close panel"
              className="size-9 desktop:size-7"
            >
              <X />
            </Button>
          </div>
        )}
      </div>

      <div className="shrink-0 px-3 pt-3 pb-2">
        <Button
          type="button"
          variant={recentlyApplied === 'all' ? 'secondary' : 'default'}
          size="sm"
          className="w-full gap-1.5"
          onClick={() => onApplyAll(image)}
        >
          {recentlyApplied === 'all' ? (
            <>
              <Check className="size-3.5 text-emerald-500" />
              All parameters applied
            </>
          ) : (
            <>
              <ArrowRightToLine className="size-3.5" />
              Apply all parameters
            </>
          )}
        </Button>
      </div>

      <div className="thin-scrollbar flex min-h-0 flex-1 flex-col gap-2.5 overflow-y-auto px-3 pb-4">
        <ParamCard
          label="Prompt"
          applied={isApplied('prompt')}
          onApply={() => onApplyField('prompt', image.prompt, 'prompt')}
        >
          <p className="thin-scrollbar max-h-28 overflow-y-auto text-xs leading-relaxed break-words whitespace-pre-wrap">
            {image.prompt}
          </p>
        </ParamCard>

        <ParamCard
          label="Negative Prompt"
          applied={isApplied('negative_prompt')}
          onApply={() => onApplyField('negative_prompt', image.negative_prompt, 'negative_prompt')}
        >
          <p
            className={cn(
              'thin-scrollbar max-h-24 overflow-y-auto text-xs leading-relaxed break-words whitespace-pre-wrap',
              !image.negative_prompt && 'italic text-muted-foreground',
            )}
          >
            {image.negative_prompt || '(None)'}
          </p>
        </ParamCard>

        <ParamCard
          label="Model"
          applied={isApplied('model')}
          onApply={() => onApplyModel(image)}
        >
          <div className="grid gap-1 font-mono text-[11px] break-all">
            <div className="font-sans text-xs font-medium">{image.architecture}</div>
            {componentEntries.map(([slot, file]) => (
              <div key={slot} className="text-muted-foreground">
                <span className="text-foreground/80">{slot}:</span> {file}
              </div>
            ))}
          </div>
        </ParamCard>

        <ParamCard
          label="Size (W × H)"
          applied={isApplied('size')}
          onApply={() => onApplySize(image.width, image.height)}
        >
          <p className="text-xs font-medium tabular-nums">
            {image.width} × {image.height}
          </p>
        </ParamCard>

        {applicableSampler && (
          <ParamCard
            label="Sampler"
            applied={isApplied('sampler')}
            onApply={() => onApplyField('sampler', applicableSampler, 'sampler')}
          >
            <p className="text-xs font-medium">{image.sampler}</p>
          </ParamCard>
        )}

        <ParamCard
          label="Steps"
          applied={isApplied('steps')}
          onApply={() => onApplyField('steps', image.steps, 'steps')}
        >
          <p className="text-xs font-medium tabular-nums">{image.steps}</p>
        </ParamCard>

        <ParamCard
          label="CFG Scale"
          applied={isApplied('cfg')}
          onApply={() => onApplyField('cfg', image.cfg, 'cfg')}
        >
          <p className="text-xs font-medium tabular-nums">{image.cfg}</p>
        </ParamCard>

        <ParamCard
          label="Seed"
          applied={isApplied('seed')}
          onApply={() => onApplyField('seed', image.seed, 'seed')}
        >
          <p className="font-mono text-xs tabular-nums">{image.seed}</p>
        </ParamCard>

        <div className="mt-1 grid gap-1 border-t pt-2.5 text-xs text-muted-foreground">
          {!applicableSampler && (
            <div className="flex items-center justify-between gap-2">
              <span>Sampler</span>
              <span className="truncate font-mono text-[11px] text-foreground/80">
                {image.sampler}
              </span>
            </div>
          )}
          <div className="flex items-center justify-between gap-2">
            <span>Duration</span>
            <span className="tabular-nums text-foreground/80">{image.duration_sec}s</span>
          </div>
          <div className="flex items-center justify-between gap-2">
            <span>Created</span>
            <span className="tabular-nums text-foreground/80">
              {new Date(image.created_at).toLocaleString('en-US')}
            </span>
          </div>
        </div>
      </div>
    </aside>
  )
}
