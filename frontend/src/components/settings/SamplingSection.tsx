import { Dices } from 'lucide-react'
import { useId } from 'react'
import { useTranslation } from 'react-i18next'
import type { ArchitectureInfo, SamplingOptions } from '@/api/client'
import { useProfileFieldMode } from '@/components/settings/profileFieldContext'
import {
  AdvancedOptions,
  GroupHeading,
  NumberSetting,
  ProfileFieldSlot,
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
  effectiveDefaultSampler,
  effectiveDefaults,
  MAX_CFG,
  MAX_STEPS,
  SDE_SAMPLERS,
  type GenerationSettings,
} from '@/lib/generation'
import { cn, highlightClass, isFieldHighlighted, type HighlightTarget } from '@/lib/utils'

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
  highlightedField: HighlightTarget
}

export function SamplingSection({
  params,
  activeArch,
  onChange,
  highlightedField,
}: SamplingSectionProps) {
  const { t } = useTranslation()
  const id = useId()
  const profileMode = useProfileFieldMode()
  const activeSampler =
    params.sampler ?? effectiveDefaultSampler(activeArch, params.variant) ?? activeArch?.samplers?.[0]
  const defaults: SamplingOptions = effectiveDefaults(activeArch, params.variant)
  const option = <K extends keyof SamplingOptions>(k: K) =>
    defaults[k] == null ? null : (params[k] ?? defaults[k])

  const prediction = option('prediction')
  const baseSamplers = availableSamplers(activeArch, prediction)
  const samplerItems =
    profileMode && params.sampler && !baseSamplers.includes(params.sampler)
      ? [params.sampler, ...baseSamplers]
      : baseSamplers
  const baseSchedules = availableSchedules(activeArch, activeSampler, prediction)
  const schedules =
    profileMode && params.scheduler && !baseSchedules.includes(params.scheduler)
      ? [params.scheduler, ...baseSchedules]
      : baseSchedules
  const shift = option('shift')
  const cfgRescale = option('cfg_rescale')
  const skipLayers = option('skip_layers')
  const slgLayers = params.slg_layers ?? defaults.slg_layers ?? []
  const slgScale = params.slg_scale ?? defaults.slg_scale ?? 0
  const skipStart = params.skip_layer_start ?? defaults.skip_layer_start ?? 0
  const skipStop = params.skip_layer_stop ?? defaults.skip_layer_stop ?? 1
  const maxLayers = activeArch?.dit_layers ?? Infinity
  const optionsHighlighted =
    (cfgRescale != null && isFieldHighlighted(highlightedField, 'options', 'cfg_rescale')) ||
    (shift != null && isFieldHighlighted(highlightedField, 'options', 'shift')) ||
    (skipLayers != null && isFieldHighlighted(highlightedField, 'options', 'skip_layers'))

  const cfgRescaleControl = (
    <ProfileFieldSlot field="cfg_rescale">
      <NumberSetting
        id={`${id}-cfg-rescale`}
        label={t('cfgRescale')}
        hideLabel={profileMode}
        value={cfgRescale ?? params.cfg_rescale ?? 0}
        min={0}
        max={1}
        step={0.05}
        disabled={!profileMode && params.cfg <= 1}
        description={params.cfg <= 1 ? t('cfgRescaleNoEffect') : t('cfgRescaleDesc')}
        className={highlightClass(highlightedField, 'options', 'cfg_rescale')}
        onChange={(v) => onChange('cfg_rescale', v)}
      />
    </ProfileFieldSlot>
  )

  const shiftControl = (
    <ProfileFieldSlot field="shift">
      <NumberSetting
        id={`${id}-shift`}
        label={t('shift')}
        hideLabel={profileMode}
        value={shift ?? params.shift ?? 1}
        min={0.1}
        max={20}
        step={0.1}
        sliderMax={10}
        description={t('shiftDesc')}
        className={highlightClass(highlightedField, 'options', 'shift')}
        onChange={(v) => onChange('shift', v)}
      />
    </ProfileFieldSlot>
  )

  const skipLayersControl = (
    <ProfileFieldSlot field="skip_layers">
      <section className={cn('grid gap-2', highlightClass(highlightedField, 'options', 'skip_layers'))}>
        {!profileMode && <span className="text-xs text-muted-foreground">{t('skipLayers')}</span>}
        <LayerListInput
          id={`${id}-skip-layers`}
          label={!profileMode && params.cfg === 1 ? t('negBranchOff') : t('negBranch')}
          value={skipLayers ?? params.skip_layers ?? []}
          maxLayers={maxLayers}
          disabled={!profileMode && params.cfg === 1}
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
                disabled={!profileMode && key === 'slg_scale' && slgLayers.length === 0}
                onValueChange={(v) => v !== null && onChange(key, v)}
                onValueCommitted={(v) =>
                  v === null && onChange(key, key === 'skip_layer_stop' ? skipStart : 0)
                }
                className="tabular-nums"
              />
            </div>
          ))}
        </div>
        {!profileMode && (
          <p className="text-[11px] text-muted-foreground">
            {t('skipLayersHelp', {
              range: Number.isFinite(maxLayers) ? t('paren', { text: `0–${maxLayers - 1}` }) : '',
            })}
          </p>
        )}
      </section>
    </ProfileFieldSlot>
  )

  return (
    <>
      {!profileMode && <GroupHeading>{t('sampling')}</GroupHeading>}
      {(samplerItems.length > 0 || schedules.length > 1) && (
        <ProfileFieldSlot field="sampler">
          {samplerItems.length > 0 && (
            <SelectSetting
              id={`${id}-sampler`}
              label={t('sampler')}
              value={params.sampler ?? samplerItems[0]}
              items={samplerItems
                .map((s) => ({
                  value: s,
                  label: s,
                  group: t(SDE_SAMPLERS.has(s) ? 'samplerGroupSde' : 'samplerGroupOde'),
                }))
                .toSorted((a, b) => Number(SDE_SAMPLERS.has(a.value)) - Number(SDE_SAMPLERS.has(b.value)))}
              className={highlightClass(highlightedField, 'sampler')}
              onValueChange={(v) => onChange('sampler', v)}
            />
          )}

          {(schedules.length > 1 || (profileMode && params.scheduler != null)) && (
            <SelectSetting
              id={`${id}-scheduler`}
              label={t('scheduleType')}
              value={params.scheduler ?? schedules[0]}
              items={schedules.map((s) => ({ value: s, label: s }))}
              className={highlightClass(highlightedField, 'sampler')}
              onValueChange={(v) => onChange('scheduler', v)}
            />
          )}
        </ProfileFieldSlot>
      )}

      <ProfileFieldSlot field="steps">
        <NumberSetting
          id={`${id}-steps`}
          label={t('steps')}
          hideLabel={profileMode}
          value={params.steps}
          min={1}
          max={MAX_STEPS}
          step={1}
          sliderMax={80}
          className={highlightClass(highlightedField, 'steps')}
          onChange={(v) => onChange('steps', v)}
        />
      </ProfileFieldSlot>

      <ProfileFieldSlot field="cfg">
        <NumberSetting
          id={`${id}-cfg`}
          label={t('cfgScale')}
          hideLabel={profileMode}
          value={params.cfg}
          min={0}
          max={MAX_CFG}
          step={0.5}
          sliderMax={20}
          className={highlightClass(highlightedField, 'cfg')}
          onChange={(v) => onChange('cfg', v)}
        />
      </ProfileFieldSlot>

      <ProfileFieldSlot field="seed">
        <section className={cn('grid gap-1.5', highlightClass(highlightedField, 'seed'))}>
          {!profileMode && (
            <Label htmlFor={`${id}-seed`} className="text-xs text-muted-foreground">
              {t('seed')}
            </Label>
          )}
          <div className="flex items-center gap-2">
            <Input
              id={`${id}-seed`}
              aria-label={profileMode ? t('seed') : undefined}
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
              className="flex-1 font-mono tabular-nums"
            />
            <Button
              type="button"
              variant="ghost"
              size="icon"
              aria-label={t('random')}
              title={t('random')}
              onClick={() => onChange('seed', null)}
              className="shrink-0 text-muted-foreground hover:text-foreground"
            >
              <Dices className="size-4" />
            </Button>
          </div>
        </section>
      </ProfileFieldSlot>

      {profileMode ? (
        <>
          {cfgRescaleControl}
          {shiftControl}
          {skipLayersControl}
        </>
      ) : (
        SAMPLING_ADVANCED_KEYS.some((k) => defaults[k] != null) && (
          <AdvancedOptions
            changed={countChangedOptions(SAMPLING_ADVANCED_KEYS, params, defaults)}
            forceOpen={optionsHighlighted}
          >
            {cfgRescale != null && cfgRescaleControl}
            {shift != null && shiftControl}
            {skipLayers != null && skipLayersControl}
          </AdvancedOptions>
        )
      )}
    </>
  )
}
