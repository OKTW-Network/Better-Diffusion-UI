import { useQuery } from '@tanstack/react-query'
import { ArrowRight, ChevronDown, Gpu } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { estimateVram, type SystemSettings } from '@/api/client'
import { vramEstimateKey } from '@/api/queryKeys'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible'
import { VRAM_LEVELS } from '@/components/vramMeta'
import type { GenerationSettings } from '@/lib/generation'
import { cn, formatBytes } from '@/lib/utils'
import {
  buildVramRequest,
  formatBytesDelta,
  peakVram,
  shouldShowVramPreview,
  VRAM_STAGES,
  vramLevelOf,
} from '@/lib/vram'

interface ProfileApplyVramCardProps {
  beforeParams: GenerationSettings
  afterParams: GenerationSettings
  beforeSystem: SystemSettings
  nextSystem: SystemSettings | null
  beforeTotal: number
  afterTotal: number
}

export function ProfileApplyVramCard({
  beforeParams,
  afterParams,
  beforeSystem,
  nextSystem,
  beforeTotal,
  afterTotal,
}: ProfileApplyVramCardProps) {
  const { t } = useTranslation()
  const [expanded, setExpanded] = useState(false)

  const afterSystem = nextSystem ?? beforeSystem
  const beforeRequest = buildVramRequest(beforeParams)
  const afterBaseRequest = buildVramRequest(afterParams)
  const afterRequest = nextSystem ? { ...afterBaseRequest, settings: nextSystem } : afterBaseRequest

  const beforeQuery = useQuery({
    queryKey: vramEstimateKey(beforeRequest, beforeSystem),
    queryFn: () => estimateVram(beforeRequest),
    retry: false,
  })
  const afterQuery = useQuery({
    queryKey: vramEstimateKey(afterBaseRequest, afterSystem),
    queryFn: () => estimateVram(afterRequest),
    retry: false,
  })

  if (afterQuery.isPending || beforeQuery.isPending) {
    return (
      <div
        aria-busy="true"
        aria-label={t('vramEstimate')}
        className="grid shrink-0 gap-2 rounded-lg border border-border/70 bg-background/60 p-3"
      >
        <div className="flex items-center justify-between gap-2">
          <div className="h-3.5 w-28 animate-pulse rounded bg-muted" />
          <div className="h-3.5 w-14 animate-pulse rounded bg-muted" />
        </div>
        <div className="flex items-baseline justify-between gap-2">
          <div className="h-4 w-44 animate-pulse rounded bg-muted" />
          <div className="h-3.5 w-9 animate-pulse rounded bg-muted" />
        </div>
        <div className="h-1.5 w-full animate-pulse rounded-full bg-muted" />
      </div>
    )
  }

  const before = beforeQuery.data
  const after = afterQuery.data
  if (!after || !shouldShowVramPreview(before, after, beforeTotal, afterTotal)) {
    return null
  }

  const afterPeak = peakVram(after)
  const beforePeak = before ? peakVram(before) : null
  const peakDelta = beforePeak !== null ? afterPeak - beforePeak : null
  const capacityChanged = beforeTotal !== afterTotal

  const afterLevelKey = vramLevelOf(afterPeak, afterTotal)
  const level = VRAM_LEVELS[afterLevelKey]
  const HeaderIcon = afterTotal ? level.Icon : Gpu

  const ramLevelKey = vramLevelOf(after.ram, after.ram_total)
  const ramLevel = VRAM_LEVELS[ramLevelKey]
  const isRamWarning = after.ram > 0 && (ramLevelKey === 'near' || ramLevelKey === 'over')
  const ramChanged = before != null && before.ram !== after.ram
  let ramMessage: 'ramUnused' | 'ramShort' | 'ramHeld' = 'ramHeld'
  if (after.ram === 0) ramMessage = 'ramUnused'
  else if (isRamWarning) ramMessage = 'ramShort'

  const fallbackScale = Math.max(afterPeak, beforePeak ?? 0)
  const pct = (used: number, capacity: number) => {
    const denom = capacity || fallbackScale
    return denom > 0 ? Math.min(100, (used / denom) * 100) : 0
  }
  const usageBar = (
    afterUsed: number,
    beforeUsed: number | null | undefined,
    {
      className,
      afterCapacity = afterTotal,
      beforeCapacity = beforeTotal,
      peak = false,
    }: {
      className?: string
      afterCapacity?: number
      beforeCapacity?: number
      peak?: boolean
    } = {},
  ) => {
    const afterPct = pct(afterUsed, afterCapacity)
    const beforePct = beforeUsed != null ? pct(beforeUsed, beforeCapacity || afterCapacity) : null
    const increased = beforePct !== null && afterPct > beforePct
    const decreased = beforePct !== null && beforePct > afterPct
    const afterFill = VRAM_LEVELS[vramLevelOf(afterUsed, afterCapacity)].fill
    return (
      <div
        aria-hidden
        className={cn(
          'flex w-full overflow-hidden rounded-full',
          peak ? 'h-1.5 bg-foreground/10' : 'h-1 bg-muted',
          className,
        )}
      >
        {increased ? (
          <>
            <div className="h-full shrink-0 bg-muted-foreground/45" style={{ width: `${beforePct}%` }} />
            <div
              className={cn('h-full shrink-0 rounded-r-full', afterFill)}
              style={{ width: `${afterPct - beforePct}%` }}
            />
          </>
        ) : (
          <>
            <div
              className={cn('h-full shrink-0', !decreased && 'rounded-r-full', afterFill)}
              style={{ width: `${afterPct}%` }}
            />
            {decreased && (
              <div
                className="h-full shrink-0 rounded-r-full bg-muted-foreground/45"
                style={{ width: `${beforePct - afterPct}%` }}
              />
            )}
          </>
        )}
      </div>
    )
  }

  let cardTone = 'border-border/70 bg-background/60'
  if (afterLevelKey === 'over' || (after.ram > 0 && ramLevelKey === 'over')) {
    cardTone = 'border-destructive/40 bg-destructive/[0.04]'
  } else if (afterLevelKey === 'near' || (after.ram > 0 && ramLevelKey === 'near')) {
    cardTone = 'border-amber-500/40 bg-amber-500/[0.06]'
  }

  let deltaBadgeClass = 'bg-muted text-foreground'
  if (peakDelta !== null && peakDelta < 0) {
    deltaBadgeClass = 'bg-emerald-500/12 text-emerald-700 dark:text-emerald-400'
  } else if (peakDelta !== null && peakDelta > 0) {
    if (afterLevelKey === 'over') deltaBadgeClass = 'bg-destructive/12 text-destructive'
    else if (afterLevelKey === 'near') deltaBadgeClass = 'bg-amber-500/15 text-amber-700 dark:text-amber-300'
  }

  return (
    <Collapsible
      open={expanded}
      onOpenChange={setExpanded}
      className={cn('shrink-0 overflow-hidden rounded-lg border', cardTone)}
    >
      <CollapsibleTrigger className="block w-full cursor-pointer p-3 text-left transition-colors outline-none hover:bg-muted/35 focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset">
        <div className="flex items-center justify-between gap-2">
          <span className="flex items-center gap-1.5 text-[11px] font-semibold tracking-wider text-muted-foreground uppercase">
            <HeaderIcon aria-hidden className={cn('size-3.5 shrink-0', afterTotal && level.icon)} />
            {t('vramEstimate')}
          </span>
          <span className="flex items-center gap-1.5 tabular-nums">
            {peakDelta !== null && peakDelta !== 0 && (
              <span
                className={cn(
                  'rounded-full px-1.5 py-0.5 text-[10px] leading-none font-medium',
                  deltaBadgeClass,
                )}
              >
                {formatBytesDelta(peakDelta)}
              </span>
            )}
            {peakDelta === 0 && !capacityChanged && (
              <span className="rounded-full bg-muted px-1.5 py-0.5 text-[10px] leading-none font-medium text-muted-foreground">
                {t('vramUnchanged')}
              </span>
            )}
            <ChevronDown
              aria-hidden
              className={cn(
                'size-3.5 shrink-0 text-muted-foreground transition-transform duration-150',
                expanded && 'rotate-180',
              )}
            />
          </span>
        </div>

        <div className="mt-1.5 flex flex-wrap items-baseline gap-x-1.5 gap-y-0.5 tabular-nums">
          {beforePeak !== null && (beforePeak !== afterPeak || capacityChanged) ? (
            <>
              <span className="text-xs text-muted-foreground">
                {formatBytes(beforePeak)}
                {capacityChanged && beforeTotal > 0 ? ` / ${formatBytes(beforeTotal)}` : ''}
              </span>
              <ArrowRight aria-hidden className="size-3 shrink-0 self-center text-muted-foreground/70" />
              <span className="text-sm font-semibold text-foreground">{formatBytes(afterPeak)}</span>
              {afterTotal > 0 && (
                <span className="text-xs text-muted-foreground">/ {formatBytes(afterTotal)}</span>
              )}
            </>
          ) : (
            <>
              <span className="text-sm font-semibold text-foreground">{formatBytes(afterPeak)}</span>
              {afterTotal > 0 && (
                <span className="text-xs text-muted-foreground">/ {formatBytes(afterTotal)}</span>
              )}
            </>
          )}
          {afterTotal > 0 && (
            <span className={cn('ml-auto text-xs font-medium', level.icon)}>
              {Math.round((afterPeak / afterTotal) * 100)}%
            </span>
          )}
        </div>

        {afterTotal > 0 && usageBar(afterPeak, beforePeak, { className: 'mt-2', peak: true })}

        {level.message && (
          <p className="mt-2 flex items-start gap-1.5 text-[11px] text-foreground">
            <level.Icon aria-hidden className={cn('mt-px size-3.5 shrink-0', level.icon)} />
            <span>{t(level.message)}</span>
          </p>
        )}

        {isRamWarning && (
          <p className="mt-1.5 flex items-start gap-1.5 text-[11px] text-foreground">
            <ramLevel.Icon aria-hidden className={cn('mt-px size-3.5 shrink-0', ramLevel.icon)} />
            <span>{t('ramShort')}</span>
          </p>
        )}
      </CollapsibleTrigger>

      <CollapsibleContent className="grid gap-3 border-t border-border/60 px-3 pt-2.5 pb-3 text-xs tabular-nums">
        <dl className="grid gap-2">
          {VRAM_STAGES.map(([stage, labelKey]) => {
            const beforeVal = before?.[stage]
            const afterVal = after[stage]
            const stageChanged = beforeVal !== undefined && beforeVal !== afterVal
            return (
              <div key={stage} className="grid grid-cols-[1fr_auto] items-baseline gap-x-3 gap-y-1">
                <dt className="text-muted-foreground">{t(labelKey)}</dt>
                <dd className="flex items-center gap-1">
                  {stageChanged && (
                    <>
                      <span className="text-muted-foreground">{formatBytes(beforeVal)}</span>
                      <ArrowRight aria-hidden className="size-3 shrink-0 text-muted-foreground/70" />
                    </>
                  )}
                  <span className={cn(afterVal === afterPeak && 'font-semibold')}>
                    {formatBytes(afterVal)}
                  </span>
                </dd>
                {usageBar(afterVal, beforeVal, { className: 'col-span-2' })}
              </div>
            )
          })}
        </dl>

        <div className="grid gap-1.5 border-t border-border/60 pt-2.5">
          <p className="flex items-baseline justify-between gap-3">
            <span className="text-muted-foreground">{t('ramEstimate')}</span>
            {(ramChanged || after.ram > 0) && (
              <span className="flex items-center gap-1">
                {ramChanged && (
                  <>
                    <span className="text-muted-foreground">{formatBytes(before.ram)}</span>
                    <ArrowRight aria-hidden className="size-3 shrink-0 text-muted-foreground/70" />
                  </>
                )}
                <span className="font-semibold">{formatBytes(after.ram)}</span>
                {after.ram_total > 0 && (
                  <span className="text-muted-foreground">/ {formatBytes(after.ram_total)}</span>
                )}
              </span>
            )}
          </p>
          {(after.ram > 0 || (before?.ram ?? 0) > 0) &&
            usageBar(after.ram, before?.ram, {
              afterCapacity: after.ram_total,
              beforeCapacity: before?.ram_total ?? after.ram_total,
            })}
          <p className="flex items-start gap-1.5 text-[11px] text-muted-foreground">
            {isRamWarning && (
              <ramLevel.Icon aria-hidden className={cn('mt-px size-3.5 shrink-0', ramLevel.icon)} />
            )}
            {t(ramMessage)}
          </p>
        </div>

        <p className="text-[11px] leading-relaxed text-muted-foreground">{t('vramApplyNote')}</p>
      </CollapsibleContent>
    </Collapsible>
  )
}
