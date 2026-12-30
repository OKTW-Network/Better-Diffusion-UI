import { RotateCcw } from 'lucide-react'
import { useId, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import type { ArchitectureInfo, CacheOptions } from '@/api/client'
import { CacheCalibration, type CacheCalibrationControl } from '@/components/settings/CacheCalibration'
import { useProfileFieldMode } from '@/components/settings/profileFieldContext'
import {
  NumberSetting,
  ProfileFieldSlot,
  SelectSetting,
} from '@/components/settings/SettingsControls'
import { Button } from '@/components/ui/button'
import { Collapsible, CollapsibleContent } from '@/components/ui/collapsible'
import { Label } from '@/components/ui/label'
import { Switch } from '@/components/ui/switch'
import { CACHE_METHODS, CACHE_PARAMS, CALIBRATED_METHODS, type CacheMethod } from '@/lib/cache'
import {
  effectiveCaches,
  effectiveDefaultSampler,
  resolvedVariantId,
  SDE_SAMPLERS,
  type GenerationSettings,
} from '@/lib/generation'
import { sameValue } from '@/lib/profiles'
import { cn, highlightClass, type HighlightTarget } from '@/lib/utils'

// Kept outside the component because closing the mobile settings sheet unmounts it
const workspaceTuned: Record<string, CacheOptions> = {}

interface CacheSectionProps {
  params: GenerationSettings
  activeArch: ArchitectureInfo | undefined
  calibration?: CacheCalibrationControl
  onChange: <K extends keyof GenerationSettings>(k: K, v: GenerationSettings[K]) => void
  highlightedField: HighlightTarget
}

export function CacheSection({
  params,
  activeArch,
  calibration,
  onChange,
  highlightedField,
}: CacheSectionProps) {
  const { t } = useTranslation()
  const id = useId()
  const profileMode = useProfileFieldMode()
  const tunedRef = useRef(profileMode ? {} : workspaceTuned)

  const cache = params.cache ?? null
  const [last, setLast] = useState(() => cache ?? (profileMode ? null : (workspaceTuned.last ?? null)))
  if (cache && cache !== last) setLast(cache)
  // the closing animation still shows the values that were just turned off
  const shown = cache ?? last

  const methods = effectiveCaches(activeArch, params.variant)
  const defaultsOf = (method: CacheMethod | undefined) => methods.find((c) => c.method === method)
  const tunedKey = (method: CacheMethod) =>
    `${params.architecture}:${resolvedVariantId(activeArch, params.variant) ?? ''}:${method}`

  const setCache = (next: CacheOptions | null) => {
    for (const used of [cache, next]) {
      if (!used) continue
      tunedRef.current[tunedKey(used.method)] = used
      tunedRef.current.last = used
    }
    onChange('cache', next)
  }
  const switchTo = (next: CacheOptions | undefined) =>
    setCache(next ? (tunedRef.current[tunedKey(next.method)] ?? next) : null)

  const defaults = defaultsOf(shown?.method)
  const values = { ...defaults, ...shown } as Record<string, number | undefined>
  const methodItems = methods.map((c) => ({ value: c.method, label: CACHE_METHODS[c.method].label }))
  if (cache && !defaults) {
    methodItems.unshift({ value: cache.method, label: CACHE_METHODS[cache.method].label })
  }

  const denoiser = activeArch?.slots[0]
  const sampler = params.sampler ?? effectiveDefaultSampler(activeArch, params.variant)

  const fields = shown && (
    <>
      {!profileMode && (
        <SelectSetting
          id={`${id}-method`}
          label={t('cacheMethod')}
          value={shown.method}
          items={methodItems}
          description={t(CACHE_METHODS[shown.method].hintKey)}
          onValueChange={(method) => switchTo(defaultsOf(method))}
        />
      )}
      {CACHE_PARAMS[shown.method].map(({ key, min, max, step, labelKey, hintKey }) => (
        <NumberSetting
          key={key}
          id={`${id}-${key}`}
          label={t(labelKey)}
          value={values[key] ?? min}
          min={min}
          max={max}
          step={step}
          description={hintKey && t(hintKey)}
          onChange={(v) =>
            setCache({ ...shown, [key]: step === 1 ? Math.round(v) : v } as CacheOptions)
          }
        />
      ))}
      <Button
        type="button"
        variant="outline"
        size="sm"
        disabled={!defaults || sameValue(values, defaults)}
        onClick={() => defaults && setCache(defaults)}
        className="justify-self-start"
      >
        <RotateCcw />
        {t('cacheRestoreDefaults')}
      </Button>
      {calibration && denoiser && CALIBRATED_METHODS.has(shown.method) && (
        <CacheCalibration
          folder={denoiser.folder}
          name={params.components?.[denoiser.key] ?? ''}
          control={calibration}
        />
      )}
    </>
  )

  if (profileMode) {
    return (
      <ProfileFieldSlot field="cache">
        <SelectSetting
          id={`${id}-method`}
          label={t('cacheMethod')}
          hideLabel
          value={cache?.method ?? 'off'}
          items={[{ value: 'off', label: t('off') }, ...methodItems]}
          onValueChange={(method) => switchTo(method === 'off' ? undefined : defaultsOf(method))}
        />
        {cache && fields}
      </ProfileFieldSlot>
    )
  }

  return (
    <Collapsible open={cache !== null} className="border-t pt-4">
      <div
        className={cn('flex items-center justify-between gap-2', highlightClass(highlightedField, 'cache'))}
      >
        <h2>
          <Label
            htmlFor={`${id}-enabled`}
            className="cursor-pointer text-[11px] font-semibold tracking-wider text-muted-foreground/80 uppercase"
          >
            {t('cache')}
          </Label>
        </h2>
        <Switch
          id={`${id}-enabled`}
          checked={cache !== null}
          disabled={!cache && methods.length === 0}
          onCheckedChange={(checked) => switchTo(checked ? (defaults ?? methods[0]) : undefined)}
        />
      </div>
      <CollapsibleContent className="-mx-2 h-(--collapsible-panel-height) overflow-hidden px-2 transition-[height] duration-200 data-ending-style:h-0 data-starting-style:h-0">
        <div className="grid gap-5 pt-3 pb-2">
          {sampler && SDE_SAMPLERS.has(sampler) && (
            <output className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-[11px] text-amber-800 dark:text-amber-300">
              {t('cacheSdeWarning', { sampler })}
            </output>
          )}
          {fields}
        </div>
      </CollapsibleContent>
    </Collapsible>
  )
}
