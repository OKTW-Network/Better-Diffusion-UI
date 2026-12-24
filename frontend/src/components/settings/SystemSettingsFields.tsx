import { useId, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import type { HealthInfo, SystemSettings } from '@/api/client'
import {
  CPU_OFFLOAD_OPTIONS,
  getGpuOptions,
  getPrecisionItems,
  PRECISION_SETTINGS,
} from '@/components/settings/options'
import { useProfileFieldMode } from '@/components/settings/profileFieldContext'
import {
  GroupHeading,
  ProfileFieldSlot,
  ProfileSwitchField,
  SelectSetting,
  SwitchSetting,
} from '@/components/settings/SettingsControls'
import { Label } from '@/components/ui/label'
import { NumberField } from '@/components/ui/number-field'
import { Switch } from '@/components/ui/switch'
import { clampDimension } from '@/lib/generation'

interface SystemSettingsFieldsProps {
  settings: SystemSettings
  onChange: <K extends keyof SystemSettings>(field: K, value: SystemSettings[K]) => void
  deviceInfo: HealthInfo | undefined
  disabled?: boolean
  fieldError?: (field: keyof SystemSettings) => string | null
}

export function SystemSettingsFields({
  settings,
  onChange,
  deviceInfo,
  disabled = false,
  fieldError,
}: SystemSettingsFieldsProps) {
  const { t } = useTranslation()
  const id = useId()
  const profileMode = useProfileFieldMode()

  const noTriton = deviceInfo?.triton === false
  const torchCompile = profileMode ? settings.torch_compile : settings.torch_compile && !noTriton
  const canQuantMatmul = profileMode || torchCompile || deviceInfo?.fused_matmul !== false
  const canInt8Attention = profileMode || deviceInfo?.int8_attention !== false
  const err = (field: keyof SystemSettings) => (fieldError ? fieldError(field) : null)
  const vaeTilingError = err('vae_tiling') ?? err('vae_tile_size')

  const gpuOptions = getGpuOptions(deviceInfo, t, profileMode ? settings.device_index : undefined)
  const gpuSelected =
    settings.device_index != null &&
    (profileMode || deviceInfo?.gpus.some((g) => g.index === settings.device_index))
      ? String(settings.device_index)
      : 'auto'

  const precisionItems = getPrecisionItems(t)
  const offloadItems = CPU_OFFLOAD_OPTIONS.map((opt) => ({
    value: opt.value,
    label: t(opt.label),
    description: t(opt.description),
  }))
  const activeOffload = offloadItems.find((opt) => opt.value === settings.cpu_offload) ?? offloadItems[0]

  const heading = (label: string) => (profileMode ? null : <GroupHeading>{label}</GroupHeading>)

  const renderSwitchField = (
    field:
      | 'torch_compile'
      | 'quant_matmul'
      | 'int8_attention'
      | 'lora_fuse'
      | 'tunable_op'
      | 'fast_safetensors'
      | 'cpu_rng',
    label: string,
    checked: boolean,
    isDisabled: boolean,
    description: ReactNode,
  ) => {
    if (profileMode) {
      return (
        <ProfileSwitchField
          field={field}
          checked={checked}
          disabled={isDisabled}
          onCheckedChange={(v) => onChange(field, v)}
        />
      )
    }
    return (
      <SwitchSetting
        id={`${id}-${field}`}
        label={label}
        checked={checked}
        disabled={isDisabled}
        onCheckedChange={(v) => onChange(field, v)}
        description={description}
        error={err(field)}
      />
    )
  }

  return (
    <>
      {heading(t('device'))}
      <ProfileFieldSlot field="device_index">
        <SelectSetting
          id={`${id}-device`}
          label="GPU"
          hideLabel={profileMode}
          value={gpuSelected}
          items={gpuOptions}
          disabled={disabled || (!profileMode && !deviceInfo?.gpus.length)}
          description={t('gpuAutoDesc')}
          error={err('device_index')}
          onValueChange={(v) => onChange('device_index', v === 'auto' ? null : Number(v))}
        />
      </ProfileFieldSlot>

      {PRECISION_SETTINGS.map(({ key, label, description }) => (
        <ProfileFieldSlot key={key} field={key}>
          <SelectSetting
            id={`${id}-${key}`}
            label={t(label)}
            hideLabel={profileMode}
            value={settings[key]}
            items={precisionItems}
            disabled={disabled}
            description={t(description)}
            error={err(key)}
            onValueChange={(v) => onChange(key, v)}
          />
        </ProfileFieldSlot>
      ))}

      {heading(t('memory'))}
      <ProfileFieldSlot field="cpu_offload">
        <SelectSetting
          id={`${id}-cpu-offload`}
          label={t('cpuOffload')}
          hideLabel={profileMode}
          value={settings.cpu_offload}
          items={offloadItems}
          disabled={disabled}
          description={activeOffload.description}
          error={err('cpu_offload')}
          onValueChange={(v) => onChange('cpu_offload', v)}
        />
      </ProfileFieldSlot>

      <ProfileFieldSlot field="vae_tiling">
        <section className="grid gap-1.5">
          <div className="flex items-center justify-between gap-2">
            <Label htmlFor={`${id}-vae-tiling`} className="text-xs text-muted-foreground">
              {profileMode ? t('enableVaeTiling') : t('vaeTiling')}
            </Label>
            <Switch
              id={`${id}-vae-tiling`}
              aria-label={t('enableVaeTiling')}
              checked={settings.vae_tiling}
              disabled={disabled}
              onCheckedChange={(checked) => onChange('vae_tiling', checked)}
            />
          </div>
          <NumberField
            id={`${id}-vae-tile-size`}
            aria-label={t('vaeTiling')}
            min={256}
            max={2048}
            step={64}
            snapOnStep
            value={settings.vae_tile_size}
            disabled={disabled || !settings.vae_tiling}
            onValueCommitted={(v) => {
              const next = clampDimension(v ?? NaN, 64)
              if (next !== settings.vae_tile_size) onChange('vae_tile_size', next)
            }}
            className="tabular-nums"
          />
          {!profileMode && (
            <p className="text-[11px] text-muted-foreground">{t('vaeTilingDesc')}</p>
          )}
          {vaeTilingError && (
            <p role="alert" className="text-[11px] break-words text-destructive">
              {vaeTilingError}
            </p>
          )}
        </section>
      </ProfileFieldSlot>

      {heading(t('performance'))}
      {renderSwitchField(
        'torch_compile',
        'torch.compile',
        torchCompile,
        disabled || (!profileMode && noTriton),
        <>
          {t('torchCompileDesc')}
          {noTriton && t('tritonUnavailable')}
        </>,
      )}

      {renderSwitchField(
        'quant_matmul',
        t('quantMatmul'),
        canQuantMatmul && settings.quant_matmul,
        disabled || !canQuantMatmul,
        t('quantMatmulDesc'),
      )}

      {renderSwitchField(
        'int8_attention',
        t('int8Attention'),
        canInt8Attention && settings.int8_attention,
        disabled || !canInt8Attention,
        t('int8AttentionDesc'),
      )}

      {renderSwitchField('lora_fuse', t('fuseLora'), settings.lora_fuse, disabled, t('fuseLoraDesc'))}

      {renderSwitchField('tunable_op', 'TunableOp', settings.tunable_op, disabled, t('tunableOpDesc'))}

      {renderSwitchField(
        'fast_safetensors',
        t('fastLoading'),
        settings.fast_safetensors,
        disabled,
        t('fastLoadingDesc'),
      )}

      {heading(t('reproducibility'))}
      {renderSwitchField('cpu_rng', t('cpuRandom'), settings.cpu_rng, disabled, t('cpuRandomDesc'))}
    </>
  )
}
