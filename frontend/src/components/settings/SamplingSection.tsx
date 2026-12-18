import { Dices } from 'lucide-react'
import { useId } from 'react'
import { useTranslation } from 'react-i18next'
import type { ArchitectureInfo, SamplingOptions } from '@/api/client'
import {
  AdvancedOptions,
  GroupHeading,
  NumberSetting,
  SelectSetting,
} from '@/components/settings/SettingsControls'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { NumberField } from '@/components/ui/number-field'
import {
  availableSamplers,
  availableSchedules,
  clampSeed,
  countChangedOptions,
  MAX_CFG,
  MAX_STEPS,
  type GenerationSettings,
} from '@/lib/generation'
import { cn, highlightClass } from '@/lib/utils'

const SAMPLING_ADVANCED_KEYS = [
  'cfg_rescale',
  'shift',
  'skip_layers',
  'slg_layers',
  'slg_scale',
  'skip_layer_start',
  'skip_layer_stop',
] as const

const parseLayers = (text: string, max: number) => [
  ...new Set(
    text
      .split(/[\s,]+/)
      .filter(Boolean)
      .map(Number)
      .filter((n) => Number.isInteger(n) && n >= 0 && n < max),
  ),
]

function LayerListInput({
  id,
  label,
  value,
  maxLayers,
  disabled = false,
  onChange,
}: {
  id: string
  label: string
  value: number[]
  maxLayers: number
  disabled?: boolean
  onChange: (v: number[]) => void
}) {
  const { t } = useTranslation()
  return (
    <div className="grid gap-1">
      <Label htmlFor={id} className="text-[11px] text-muted-foreground">
        {label}
      </Label>
      <Input
        // remount on value change so the uncontrolled field resyncs
        key={value.join(',')}
        id={id}
        inputMode="numeric"
        placeholder={t('none')}
        defaultValue={value.join(', ')}
        disabled={disabled}
        onBlur={(e) => {
          const next = parseLayers(e.target.value, maxLayers)
          e.target.value = next.join(', ')
          onChange(next)
        }}
        onKeyDown={(e) => {
          if (e.key === 'Enter') e.currentTarget.blur()
        }}
        className="font-mono tabular-nums"
      />
    </div>
  )
}

interface SamplingSectionProps {
  params: GenerationSettings
  activeArch: ArchitectureInfo | undefined
  onChange: <K extends keyof GenerationSettings>(k: K, v: GenerationSettings[K]) => void
  highlightedField: string | null
}

export function SamplingSection({
  params,
  activeArch,
  onChange,
  highlightedField,
}: SamplingSectionProps) {
  const { t } = useTranslation()
  const id = useId()
  const activeSampler = params.sampler ?? activeArch?.default_sampler ?? activeArch?.samplers?.[0]
  const defaults: SamplingOptions = activeArch?.defaults ?? {}
  const option = <K extends keyof SamplingOptions>(k: K) =>
    defaults[k] == null ? null : (params[k] ?? defaults[k])

  const prediction = option('prediction')
  const samplerItems = availableSamplers(activeArch, prediction)
  const schedules = availableSchedules(activeArch, activeSampler, prediction)
  const shift = option('shift')
  const cfgRescale = option('cfg_rescale')
  const skipLayers = option('skip_layers')
  const slgLayers = option('slg_layers') ?? []
  const slgScale = option('slg_scale') ?? 0
  const skipStart = option('skip_layer_start') ?? 0
  const skipStop = option('skip_layer_stop') ?? 1
  const maxLayers = activeArch?.dit_layers ?? Infinity
  const optionsHighlighted = highlightedField === 'options' || highlightedField === 'all'

  return (
    <>
      <GroupHeading>{t('sampling')}</GroupHeading>
      {samplerItems.length > 0 && (
        <SelectSetting
          id={`${id}-sampler`}
          label={t('sampler')}
          value={params.sampler ?? samplerItems[0]}
          items={samplerItems.map((s) => ({ value: s, label: s }))}
          className={highlightClass(highlightedField, 'sampler')}
          onValueChange={(v) => onChange('sampler', v)}
        />
      )}

      {schedules.length > 1 && (
        <SelectSetting
          id={`${id}-scheduler`}
          label={t('scheduleType')}
          value={params.scheduler ?? schedules[0]}
          items={schedules.map((s) => ({ value: s, label: s }))}
          className={highlightClass(highlightedField, 'sampler')}
          onValueChange={(v) => onChange('scheduler', v)}
        />
      )}

      <NumberSetting
        id={`${id}-steps`}
        label={t('steps')}
        value={params.steps}
        min={1}
        max={MAX_STEPS}
        step={1}
        sliderMax={80}
        className={highlightClass(highlightedField, 'steps')}
        onChange={(v) => onChange('steps', v)}
      />

      <NumberSetting
        id={`${id}-cfg`}
        label={t('cfgScale')}
        value={params.cfg}
        min={0}
        max={MAX_CFG}
        step={0.5}
        sliderMax={20}
        className={highlightClass(highlightedField, 'cfg')}
        onChange={(v) => onChange('cfg', v)}
      />

      <section className={cn('grid gap-0.5', highlightClass(highlightedField, 'seed'))}>
        <div className="flex items-center justify-between gap-2">
          <Label htmlFor={`${id}-seed`} className="text-xs text-muted-foreground">
            {t('seed')}
          </Label>
          <Button
            type="button"
            variant="ghost"
            size="xs"
            onClick={() => onChange('seed', null)}
            className="h-9 gap-1 px-2.5 text-muted-foreground hover:text-foreground"
          >
            <Dices className="size-3" />
            {t('random')}
          </Button>
        </div>
        <Input
          id={`${id}-seed`}
          inputMode="numeric"
          placeholder={t('random')}
          value={params.seed ?? ''}
          onChange={(e) => {
            const digits = e.target.value.replace(/\D/g, '')
            onChange('seed', digits ? clampSeed(digits) : null)
          }}
          onKeyDown={(e) => {
            if (e.key === 'Enter') e.currentTarget.blur()
          }}
          className="font-mono tabular-nums"
        />
      </section>

      {SAMPLING_ADVANCED_KEYS.some((k) => defaults[k] != null) && (
        <AdvancedOptions
          changed={countChangedOptions(SAMPLING_ADVANCED_KEYS, params, defaults)}
          forceOpen={optionsHighlighted}
        >
          {cfgRescale != null && (
            <NumberSetting
              id={`${id}-cfg-rescale`}
              label={t('cfgRescale')}
              value={cfgRescale}
              min={0}
              max={1}
              step={0.05}
              disabled={params.cfg <= 1}
              description={params.cfg <= 1 ? t('cfgRescaleNoEffect') : t('cfgRescaleDesc')}
              className={highlightClass(highlightedField, 'options')}
              onChange={(v) => onChange('cfg_rescale', v)}
            />
          )}

          {shift != null && (
            <NumberSetting
              id={`${id}-shift`}
              label={t('shift')}
              value={shift}
              min={0.1}
              max={20}
              step={0.1}
              sliderMax={10}
              description={t('shiftDesc')}
              className={highlightClass(highlightedField, 'options')}
              onChange={(v) => onChange('shift', v)}
            />
          )}

          {skipLayers != null && (
            <section className={cn('grid gap-2', highlightClass(highlightedField, 'options'))}>
              <span className="text-xs text-muted-foreground">{t('skipLayers')}</span>
              <LayerListInput
                id={`${id}-skip-layers`}
                label={params.cfg === 1 ? t('negBranchOff') : t('negBranch')}
                value={skipLayers}
                maxLayers={maxLayers}
                disabled={params.cfg === 1}
                onChange={(v) => onChange('skip_layers', v)}
              />
              <LayerListInput
                id={`${id}-slg-layers`}
                label={t('slgExtraPass')}
                value={slgLayers}
                maxLayers={maxLayers}
                onChange={(v) => onChange('slg_layers', v)}
              />
              <div className="grid grid-cols-3 gap-1.5">
                {(
                  [
                    ['slg_scale', t('slgScale'), slgScale, 10],
                    ['skip_layer_start', t('start'), skipStart, skipStop],
                    ['skip_layer_stop', t('end'), skipStop, 1],
                  ] as const
                ).map(([key, label, value, max]) => (
                  <div key={key} className="grid gap-1">
                    <Label
                      htmlFor={`${id}-${key}`}
                      className="text-[11px] text-muted-foreground"
                    >
                      {label}
                    </Label>
                    <NumberField
                      id={`${id}-${key}`}
                      min={key === 'skip_layer_stop' ? skipStart : 0}
                      max={max}
                      step={key === 'slg_scale' ? 0.5 : 0.05}
                      value={value}
                      disabled={key === 'slg_scale' && slgLayers.length === 0}
                      onValueChange={(v) => v !== null && onChange(key, v)}
                      onValueCommitted={(v) =>
                        v === null && onChange(key, key === 'skip_layer_stop' ? skipStart : 0)
                      }
                      className="tabular-nums"
                    />
                  </div>
                ))}
              </div>
              <p className="text-[11px] text-muted-foreground">
                {t('skipLayersHelp', {
                  range: Number.isFinite(maxLayers) ? t('paren', { text: `0–${maxLayers - 1}` }) : '',
                })}
              </p>
            </section>
          )}
        </AdvancedOptions>
      )}
    </>
  )
}
