import { ArrowRightToLine, Check, SlidersHorizontal, X } from 'lucide-react'
import type { ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import {
  SAMPLING_OPTION_KEYS,
  type CacheOptions,
  type GenerateParams,
  type ImageMeta,
  type SamplingOptions,
} from '@/api/client'
import { Button } from '@/components/ui/button'
import { CPU_OFFLOAD_LABEL_BY_MODE } from '@/components/settings/options'
import { OVERHEAD_LABELS } from '@/i18n'
import { CACHE_METHODS, cacheParamValues } from '@/lib/cache'
import { formatStageDuration } from '@/lib/generation'
import { cn } from '@/lib/utils'

const TIMING_STAGES = [
  ['downloading', 'stageDownloading'],
  ['loading', 'stageLoading'],
  ['encoding', 'stageEncoding'],
  ['generating', 'stageGenerating'],
  ['decoding', 'stageDecoding'],
] as const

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

export type InspectedParams = Omit<ImageMeta, 'id' | 'model' | 'duration_sec' | 'created_at'> &
  Partial<Pick<ImageMeta, 'duration_sec' | 'created_at'>>

interface ParamsInspectorPanelProps {
  params: InspectedParams
  recentlyApplied: string | null
  applicableSampler?: Pick<GenerateParams, 'sampler' | 'scheduler'> | null
  optionDefaults?: SamplingOptions
  supportedCaches?: CacheOptions[]
  onApplyFields: (patch: Partial<GenerateParams>, feedbackKey: string) => void
  onApplyModel: (params: InspectedParams) => void
  onApplySize: (width: number, height: number) => void
  onApplyAll: (params: InspectedParams) => void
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

export function ParamsInspectorPanel({
  params,
  recentlyApplied,
  applicableSampler = null,
  optionDefaults,
  supportedCaches,
  onApplyFields,
  onApplyModel,
  onApplySize,
  onApplyAll,
  onClose,
  className,
}: ParamsInspectorPanelProps) {
  const { t, i18n } = useTranslation()
  const isApplied = (key: string) => recentlyApplied === key || recentlyApplied === 'all'
  const componentEntries = Object.entries(params.components)
  const samplerLabel = params.scheduler ? `${params.sampler} · ${params.scheduler}` : params.sampler
  const isApplicable = (k: keyof SamplingOptions) => optionDefaults?.[k] != null
  const optionEntries = SAMPLING_OPTION_KEYS.flatMap((k) => {
    const v = params[k]
    return k === 'a1111_prompt' || v === null || v === undefined ? [] : [[k, v] as const]
  })
  const applicableOptions = optionEntries.filter(([k]) => isApplicable(k))
  const a1111Patch =
    params.a1111_prompt != null && isApplicable('a1111_prompt')
      ? { a1111_prompt: params.a1111_prompt }
      : {}
  const optionText = (v: (typeof optionEntries)[number][1]) => {
    if (Array.isArray(v)) return v.join(', ') || t('none')
    if (typeof v === 'boolean') return t(v ? 'on' : 'off')
    return String(v)
  }
  const { cache } = params
  const cacheApplicable = supportedCaches?.some((c) => c.method === cache?.method) ?? false
  const batchSize = params.batch_size ?? 1
  const batchCount = params.batch_count ?? 1
  const batchRows =
    batchSize > 1 || batchCount > 1
      ? [
          { label: t('batchSize'), value: String(batchSize), tabular: true },
          { label: t('batchCount'), value: String(batchCount), tabular: true },
          ...(params.batch_seed_mode
            ? [
                {
                  label: t('batchSeedMode'),
                  value: t(params.batch_seed_mode === 'random' ? 'seedModeRandom' : 'seedModeIncrement'),
                  tabular: false,
                },
              ]
            : []),
          ...(params.batch_pos != null
            ? [{ label: t('batchPos'), value: `#${params.batch_pos + 1} / ${batchSize * batchCount}`, tabular: true }]
            : []),
        ]
      : null
  const timingRows = params.timings
    ? [
        ...TIMING_STAGES.flatMap(([key, labelKey]) => {
          const val = params.timings?.[key]
          return val != null ? [{ key, label: t(labelKey), value: val, overhead: false }] : []
        }),
        ...OVERHEAD_LABELS.flatMap(([key, labelKey]) => {
          const val = params.timings?.[key]
          return val != null
            ? [{ key, label: t('timingIncl', { label: t(labelKey) }), value: val, overhead: true }]
            : []
        }),
      ]
    : []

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
          onClick={() => onApplyAll(params)}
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
          onApply={() => onApplyFields({ prompt: params.prompt, ...a1111Patch }, 'prompt')}
        >
          <p className="thin-scrollbar max-h-28 overflow-y-auto text-xs leading-relaxed break-words whitespace-pre-wrap">
            {params.prompt}
          </p>
          {params.a1111_prompt != null && (
            <div
              title={isApplicable('a1111_prompt') ? undefined : t('notUsedByArch')}
              className={cn(
                'mt-1.5 flex items-center justify-between gap-2 border-t border-border/50 pt-1.5 text-[11px]',
                !isApplicable('a1111_prompt') && 'opacity-50',
              )}
            >
              <span className="text-muted-foreground">{t('a1111Prompt')}</span>
              <span className="font-medium">{t(params.a1111_prompt ? 'on' : 'off')}</span>
            </div>
          )}
        </ParamCard>

        <ParamCard
          label={t('negativePrompt')}
          applied={isApplied('negative_prompt')}
          onApply={() =>
            onApplyFields(
              { negative_prompt: params.negative_prompt, ...a1111Patch },
              'negative_prompt',
            )
          }
        >
          <p
            className={cn(
              'thin-scrollbar max-h-24 overflow-y-auto text-xs leading-relaxed break-words whitespace-pre-wrap',
              !params.negative_prompt && 'italic text-muted-foreground',
            )}
          >
            {params.negative_prompt || t('noneParen')}
          </p>
        </ParamCard>

        <ParamCard
          label={t('model')}
          applied={isApplied('model')}
          onApply={() => onApplyModel(params)}
        >
          <div className="grid gap-1 font-mono text-[11px] break-all">
            <div className="font-sans text-xs font-medium">
              {params.variant ? `${params.architecture} (${params.variant})` : params.architecture}
            </div>
            {componentEntries.map(([slot, file]) => (
              <div key={slot} className="text-muted-foreground">
                <span className="text-foreground/80">{slot}:</span> {file}
              </div>
            ))}
            {params.loras?.map((lora) => (
              <div key={lora.file} className="text-muted-foreground">
                <span className="text-foreground/80">LoRA:</span> {lora.file} ({lora.weight})
              </div>
            ))}
          </div>
        </ParamCard>

        <ParamCard
          label={t('sizeWH')}
          applied={isApplied('dimensions')}
          onApply={() => onApplySize(params.width, params.height)}
        >
          <p className="text-xs font-medium tabular-nums">
            {params.width} × {params.height}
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
          onApply={() => onApplyFields({ steps: params.steps }, 'steps')}
        >
          <p className="text-xs font-medium tabular-nums">{params.steps}</p>
        </ParamCard>

        <ParamCard
          label={t('cfgScale')}
          applied={isApplied('cfg')}
          onApply={() => onApplyFields({ cfg: params.cfg }, 'cfg')}
        >
          <p className="text-xs font-medium tabular-nums">{params.cfg}</p>
        </ParamCard>

        <ParamCard
          label={t('seed')}
          applied={isApplied('seed')}
          onApply={() => onApplyFields({ seed: params.seed }, 'seed')}
        >
          <p className="font-mono text-xs tabular-nums">{params.seed}</p>
        </ParamCard>

        {cache && (
          <ParamCard
            label={t('cache')}
            applied={isApplied('cache')}
            onApply={cacheApplicable ? () => onApplyFields({ cache }, 'cache') : undefined}
          >
            <div
              title={cacheApplicable ? undefined : t('notUsedByArch')}
              className={cn('grid gap-0.5 text-xs', !cacheApplicable && 'opacity-50')}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-muted-foreground">{t('cacheMethod')}</span>
                <span className="font-medium">{CACHE_METHODS[cache.method].label}</span>
              </div>
              {cacheParamValues(cache).map(({ key, labelKey, value }) => (
                <div key={key} className="flex items-center justify-between gap-2">
                  <span className="text-muted-foreground">{t(labelKey)}</span>
                  <span className="font-medium tabular-nums">{value}</span>
                </div>
              ))}
            </div>
          </ParamCard>
        )}

        {batchRows && (
          <ParamCard
            label={t('batch')}
            applied={recentlyApplied === 'batch'}
            onApply={() =>
              onApplyFields(
                {
                  batch_size: batchSize,
                  batch_count: batchCount,
                  ...(params.batch_seed_mode ? { batch_seed_mode: params.batch_seed_mode } : {}),
                },
                'batch',
              )
            }
          >
            <div className="grid gap-0.5 text-xs">
              {batchRows.map((row) => (
                <div key={row.label} className="flex items-center justify-between gap-2">
                  <span className="text-muted-foreground">{row.label}</span>
                  <span className={cn('font-medium', row.tabular && 'tabular-nums')}>{row.value}</span>
                </div>
              ))}
            </div>
          </ParamCard>
        )}

        {(!applicableSampler || params.created_at) && (
          <div className="mt-1 grid gap-1 border-t pt-2.5 text-xs text-muted-foreground">
            {!applicableSampler && (
              <div className="flex items-center justify-between gap-2">
                <span>{t('sampler')}</span>
                <span className="truncate font-mono text-[11px] text-foreground/80">
                  {samplerLabel}
                </span>
              </div>
            )}
            {params.created_at && (
              <>
                {params.duration_sec != null && (
                  <div className="flex items-center justify-between gap-2">
                    <span>{t('duration')}</span>
                    <span className="tabular-nums text-foreground/80">
                      {formatStageDuration(params.duration_sec)}
                    </span>
                  </div>
                )}
                {timingRows.length > 0 && (
                  <div className="grid gap-0.5 pl-2.5 text-[11px]">
                    {timingRows.map((row) => (
                      <div
                        key={row.key}
                        className={cn(
                          'flex items-center justify-between gap-2',
                          row.overhead && 'text-muted-foreground/80',
                        )}
                      >
                        <span>{row.label}</span>
                        <span className={cn('tabular-nums', !row.overhead && 'text-foreground/70')}>
                          {formatStageDuration(row.value)}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
                {params.cpu_offload && (
                  <div className="flex items-center justify-between gap-2">
                    <span>{t('cpuOffload')}</span>
                    <span className="truncate text-foreground/80">
                      {t(CPU_OFFLOAD_LABEL_BY_MODE[params.cpu_offload])}
                    </span>
                  </div>
                )}
                <div className="flex items-center justify-between gap-2">
                  <span>{t('created')}</span>
                  <span className="tabular-nums text-foreground/80">
                    {new Date(params.created_at).toLocaleString(i18n.language)}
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
