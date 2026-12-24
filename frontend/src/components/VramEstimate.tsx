import { keepPreviousData, useQuery } from '@tanstack/react-query'
import { Gpu, Info, TriangleAlert } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import { estimateVram, getSettings, type VramRequest } from '@/api/client'
import { SETTINGS_KEY, vramEstimateKey } from '@/api/queryKeys'
import {
  Popover,
  PopoverContent,
  PopoverDescription,
  PopoverTitle,
  PopoverTrigger,
} from '@/components/ui/popover'
import { Progress } from '@/components/ui/progress'
import type { GenerationSettings } from '@/lib/generation'
import { cn, formatBytes } from '@/lib/utils'

const STAGES = [
  ['encoding', 'stageEncoding'],
  ['generating', 'stageGenerating'],
  ['finishing', 'stageFinishing'],
] as const

const LEVELS = {
  unknown: {
    bar: '**:data-[slot=progress-indicator]:bg-muted-foreground',
    icon: 'text-muted-foreground',
    Icon: Info,
    message: 'vramUnknown',
  },
  ok: { bar: '**:data-[slot=progress-indicator]:bg-emerald-500', icon: '', Icon: Gpu, message: null },
  near: {
    bar: '**:data-[slot=progress-indicator]:bg-amber-500',
    icon: 'text-amber-500',
    Icon: TriangleAlert,
    message: 'vramNear',
  },
  over: {
    bar: '**:data-[slot=progress-indicator]:bg-destructive',
    icon: 'text-destructive',
    Icon: TriangleAlert,
    message: 'vramOver',
  },
} as const

function levelOf(used: number, total: number) {
  if (!total) return LEVELS.unknown
  if (used > total) return LEVELS.over
  return used > total * 0.9 ? LEVELS.near : LEVELS.ok
}

/** `total` is 0 when the driver reports no capacity. */
export function VramEstimate({ params, total }: { params: GenerationSettings; total: number }) {
  const { t } = useTranslation()
  const settings = useQuery({ queryKey: SETTINGS_KEY, queryFn: getSettings, staleTime: Infinity }).data
  const request: VramRequest = {
    architecture: params.architecture,
    components: params.components,
    loras: params.loras?.map((l) => l.file),
    width: params.width,
    height: params.height,
    cfg: params.cfg,
    slg_layers: params.slg_layers,
    slg_scale: params.slg_scale,
    batch_size: params.batch_size ?? 1,
    cache: params.cache,
  }
  const { data: estimate } = useQuery({
    queryKey: vramEstimateKey(request, settings),
    queryFn: () => estimateVram(request),
    enabled: settings !== undefined,
    placeholderData: keepPreviousData,
  })
  if (!estimate) return null

  const peak = Math.max(...STAGES.map(([stage]) => estimate[stage]))
  const level = levelOf(peak, total)
  const message = level.message && t(level.message)
  const TriggerIcon = total ? level.Icon : Gpu
  const usage = total ? `${formatBytes(peak)} / ${formatBytes(total)}` : formatBytes(peak)
  const usageBar = (used: number, className: string, capacity = total) => (
    <Progress
      aria-hidden
      value={Math.min(100, (used / (capacity || peak)) * 100)}
      className={cn(levelOf(used, capacity).bar, className)}
    />
  )
  const { ram, ram_total: ramTotal } = estimate
  const ramLevel = levelOf(ram, ramTotal)
  const ramMessage = ramLevel.message ? 'ramShort' : 'ramHeld'
  return (
    <Popover>
      <PopoverTrigger
        openOnHover
        delay={150}
        aria-label={[t('vramEstimate'), usage, message].filter(Boolean).join(', ')}
        className="-mx-1.5 mt-1 -mb-1.5 flex h-8 basis-[calc(100%+--spacing(3))] cursor-pointer items-center gap-1.5 rounded-md px-1.5 text-[11px] font-medium text-muted-foreground transition-colors outline-none hover:bg-muted hover:text-foreground focus-visible:ring-3 focus-visible:ring-ring/50 data-popup-open:bg-muted data-popup-open:text-foreground desktop:h-6"
      >
        <TriggerIcon aria-hidden className={cn('size-3.5 shrink-0', total && level.icon)} />
        VRAM
        {total ? (
          usageBar(
            peak,
            'ml-1 flex-1 **:data-[slot=progress-track]:h-1.5 **:data-[slot=progress-track]:bg-foreground/10',
          )
        ) : (
          <span className="ml-auto tabular-nums">≈ {usage}</span>
        )}
      </PopoverTrigger>
      <PopoverContent side="left" align="start" sideOffset={18} className="gap-3 p-3.5 tabular-nums">
        <div>
          <PopoverTitle className="text-xs text-muted-foreground">{t('vramEstimate')}</PopoverTitle>
          <p className="mt-1 flex items-baseline gap-1.5">
            <span className="text-xl font-semibold">{formatBytes(peak)}</span>
            {total > 0 && (
              <>
                <span className="text-xs text-muted-foreground">/ {formatBytes(total)}</span>
                <span className="ml-auto text-xs font-medium">{Math.round((peak / total) * 100)}%</span>
              </>
            )}
          </p>
          {message && (
            <p className="mt-1.5 flex items-start gap-1.5 text-xs">
              <level.Icon aria-hidden className={cn('mt-px size-3.5 shrink-0', level.icon)} />
              {message}
            </p>
          )}
        </div>
        <dl className="grid gap-2.5 border-t pt-3 text-xs">
          {STAGES.map(([stage, label]) => (
            <div key={stage} className="grid grid-cols-[1fr_auto] gap-x-3 gap-y-1.5">
              <dt className="text-muted-foreground">{t(label)}</dt>
              <dd className={cn(estimate[stage] === peak && 'font-semibold')}>
                {formatBytes(estimate[stage])}
              </dd>
              {usageBar(estimate[stage], 'col-span-2')}
            </div>
          ))}
        </dl>
        <div className="grid gap-1.5 border-t pt-3 text-xs">
          <p className="flex items-baseline justify-between gap-3">
            <span className="text-muted-foreground">{t('ramEstimate')}</span>
            {ram > 0 && (
              <span>
                <span className="font-semibold">{formatBytes(ram)}</span>
                <span className="text-muted-foreground"> / {formatBytes(ramTotal)}</span>
              </span>
            )}
          </p>
          {ram > 0 && usageBar(ram, '', ramTotal)}
          <p className="flex items-start gap-1.5 text-[11px] text-muted-foreground">
            {ramLevel.message && (
              <ramLevel.Icon aria-hidden className={cn('mt-px size-3.5 shrink-0', ramLevel.icon)} />
            )}
            {t(ram === 0 ? 'ramUnused' : ramMessage)}
          </p>
        </div>
        <PopoverDescription className="text-[11px] leading-relaxed text-balance">
          {t('vramNote')}
        </PopoverDescription>
      </PopoverContent>
    </Popover>
  )
}
