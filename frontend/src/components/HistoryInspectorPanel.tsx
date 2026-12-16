import { ArrowRightToLine, Check, SlidersHorizontal, X } from 'lucide-react'
import type { ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import {
  SAMPLING_OPTION_KEYS,
  type GenerateParams,
  type ImageMeta,
  type SamplingOptions,
} from '@/api/client'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'

const OPTION_LABELS = {
  shift: 'shift',
  clip_skip: 'clipSkip',
  prediction: 'prediction',
  cfg_rescale: 'cfgRescale',
  a1111_prompt: 'a1111Prompt',
  skip_layers: 'skipLayers',
  slg_layers: 'slgLayers',
  slg_scale: 'slgScale',
  skip_layer_start: 'skipStart',
  skip_layer_stop: 'skipEnd',
} as const satisfies Record<(typeof SAMPLING_OPTION_KEYS)[number], string>

export type InspectedImage = Omit<ImageMeta, 'id' | 'model' | 'duration_sec' | 'created_at'> &
  Partial<Pick<ImageMeta, 'duration_sec' | 'created_at'>>

interface HistoryInspectorPanelProps {
  image: InspectedImage
  recentlyApplied: string | null
  applicableSampler?: Pick<GenerateParams, 'sampler' | 'scheduler'> | null
  optionDefaults?: SamplingOptions
  onApplyFields: (patch: Partial<GenerateParams>, feedbackKey: string) => void
  onApplyModel: (image: InspectedImage) => void
  onApplySize: (width: number, height: number) => void
  onApplyAll: (image: InspectedImage) => void
  onClose?: () => void
  className?: string
}

interface ParamCardProps {
  label: string
  applied: boolean
  onApply?: () => void
  children: ReactNode
}

function ParamCard({ label, applied, onApply, children }: ParamCardProps) {
  const { t } = useTranslation()
  return (
    <div className="flex flex-col gap-1.5 rounded-lg border border-border/70 bg-background/70 p-2.5">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] font-medium text-muted-foreground">{label}</span>
        {onApply && (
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
                {t('applied')}
              </>
            ) : (
              <>
                <ArrowRightToLine className="size-3" />
                {t('apply')}
              </>
            )}
          </Button>
        )}
      </div>
      <div>{children}</div>
    </div>
  )
}

export function HistoryInspectorPanel({
  image,
  recentlyApplied,
  applicableSampler = null,
  optionDefaults,
  onApplyFields,
  onApplyModel,
  onApplySize,
  onApplyAll,
  onClose,
  className,
}: HistoryInspectorPanelProps) {
  const { t, i18n } = useTranslation()
  const isApplied = (key: string) => recentlyApplied === key || recentlyApplied === 'all'
  const componentEntries = Object.entries(image.components)
  const samplerLabel = image.scheduler ? `${image.sampler} · ${image.scheduler}` : image.sampler
  const optionEntries = SAMPLING_OPTION_KEYS.flatMap((k) => {
    const v = image[k]
    return v === null || v === undefined ? [] : [[k, v] as const]
  })
  const isApplicable = (k: keyof SamplingOptions) => optionDefaults?.[k] != null
  const applicableOptions = optionEntries.filter(([k]) => isApplicable(k))
  const optionText = (v: (typeof optionEntries)[number][1]) => {
    if (Array.isArray(v)) return v.join(', ') || t('none')
    if (typeof v === 'boolean') return t(v ? 'on' : 'off')
    return String(v)
  }

  return (
    <aside
      aria-label={t('parameters')}
      className={cn(
        'flex h-full min-h-0 w-64 shrink-0 flex-col border-r bg-card/60 xl:w-72',
        className,
      )}
    >
      <div className="flex shrink-0 items-center justify-between gap-2 border-b px-3 py-2.5">
        <div className="flex items-center gap-1.5">
          <SlidersHorizontal className="size-4 text-muted-foreground" />
          <h2 className="text-sm font-medium">{t('parameters')}</h2>
        </div>
        {onClose && (
          <div className="flex items-center gap-1">
            <Button
              type="button"
              variant="ghost"
              size="icon-sm"
              onClick={onClose}
              title={t('closePanel')}
              aria-label={t('closePanel')}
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
          className="h-9 w-full gap-1.5 desktop:h-8"
          onClick={() => onApplyAll(image)}
        >
          {recentlyApplied === 'all' ? (
            <>
              <Check className="size-3.5 text-emerald-500" />
              {t('allApplied')}
            </>
          ) : (
            <>
              <ArrowRightToLine className="size-3.5" />
              {t('applyAll')}
            </>
          )}
        </Button>
      </div>

      <div className="thin-scrollbar flex min-h-0 flex-1 flex-col gap-2.5 overflow-y-auto px-3 pb-4">
        <ParamCard
          label={t('prompt')}
          applied={isApplied('prompt')}
          onApply={() => onApplyFields({ prompt: image.prompt }, 'prompt')}
        >
          <p className="thin-scrollbar max-h-28 overflow-y-auto text-xs leading-relaxed break-words whitespace-pre-wrap">
            {image.prompt}
          </p>
        </ParamCard>

        <ParamCard
          label={t('negativePrompt')}
          applied={isApplied('negative_prompt')}
          onApply={() =>
            onApplyFields({ negative_prompt: image.negative_prompt }, 'negative_prompt')
          }
        >
          <p
            className={cn(
              'thin-scrollbar max-h-24 overflow-y-auto text-xs leading-relaxed break-words whitespace-pre-wrap',
              !image.negative_prompt && 'italic text-muted-foreground',
            )}
          >
            {image.negative_prompt || t('noneParen')}
          </p>
        </ParamCard>

        <ParamCard
          label={t('model')}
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
            {image.loras?.map((lora) => (
              <div key={lora.file} className="text-muted-foreground">
                <span className="text-foreground/80">LoRA:</span> {lora.file} ({lora.weight})
              </div>
            ))}
          </div>
        </ParamCard>

        <ParamCard
          label={t('sizeWH')}
          applied={isApplied('size')}
          onApply={() => onApplySize(image.width, image.height)}
        >
          <p className="text-xs font-medium tabular-nums">
            {image.width} × {image.height}
          </p>
        </ParamCard>

        {applicableSampler && (
          <ParamCard
            label={t('sampler')}
            applied={isApplied('sampler')}
            onApply={() => onApplyFields(applicableSampler, 'sampler')}
          >
            <p className="text-xs font-medium">{samplerLabel}</p>
          </ParamCard>
        )}

        {optionEntries.length > 0 && (
          <ParamCard
            label={t('samplingOptions')}
            applied={isApplied('options')}
            onApply={
              applicableOptions.length > 0
                ? () => onApplyFields(Object.fromEntries(applicableOptions), 'options')
                : undefined
            }
          >
            <div className="grid gap-0.5 text-xs">
              {optionEntries.map(([k, v]) => (
                <div
                  key={k}
                  title={isApplicable(k) ? undefined : t('notUsedByArch')}
                  className={cn(
                    'flex items-center justify-between gap-2',
                    !isApplicable(k) && 'opacity-50',
                  )}
                >
                  <span className="text-muted-foreground">{t(OPTION_LABELS[k])}</span>
                  <span className="font-medium tabular-nums">
                    {optionText(v)}
                  </span>
                </div>
              ))}
            </div>
          </ParamCard>
        )}

        <ParamCard
          label={t('steps')}
          applied={isApplied('steps')}
          onApply={() => onApplyFields({ steps: image.steps }, 'steps')}
        >
          <p className="text-xs font-medium tabular-nums">{image.steps}</p>
        </ParamCard>

        <ParamCard
          label={t('cfgScale')}
          applied={isApplied('cfg')}
          onApply={() => onApplyFields({ cfg: image.cfg }, 'cfg')}
        >
          <p className="text-xs font-medium tabular-nums">{image.cfg}</p>
        </ParamCard>

        <ParamCard
          label={t('seed')}
          applied={isApplied('seed')}
          onApply={() => onApplyFields({ seed: image.seed }, 'seed')}
        >
          <p className="font-mono text-xs tabular-nums">{image.seed}</p>
        </ParamCard>

        {(!applicableSampler || image.created_at) && (
          <div className="mt-1 grid gap-1 border-t pt-2.5 text-xs text-muted-foreground">
            {!applicableSampler && (
              <div className="flex items-center justify-between gap-2">
                <span>{t('sampler')}</span>
                <span className="truncate font-mono text-[11px] text-foreground/80">
                  {samplerLabel}
                </span>
              </div>
            )}
            {image.created_at && (
              <>
                <div className="flex items-center justify-between gap-2">
                  <span>{t('duration')}</span>
                  <span className="tabular-nums text-foreground/80">{image.duration_sec}s</span>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span>{t('created')}</span>
                  <span className="tabular-nums text-foreground/80">
                    {new Date(image.created_at).toLocaleString(i18n.language)}
                  </span>
                </div>
              </>
            )}
          </div>
        )}
      </div>
    </aside>
  )
}
