import { useEffect, useId, useState, type ReactNode } from 'react'
import { useMutation } from '@tanstack/react-query'
import { Power, Trash2 } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import {
  collectGarbage,
  shutdownServer,
  type CpuOffloadMode,
  type DeviceInfo,
  type ModelsCatalog,
  type Precision,
  type SystemSettings,
} from '@/api/client'
import { GroupHeading } from '@/components/GenerationSettingsTab'
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from '@/components/ui/alert-dialog'
import { Button } from '@/components/ui/button'
import { Label } from '@/components/ui/label'
import { NumberField } from '@/components/ui/number-field'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { Switch } from '@/components/ui/switch'
import { LANGUAGES } from '@/i18n'
import { clampDimension } from '@/lib/utils'

interface SystemSettingsTabProps {
  catalog: ModelsCatalog | undefined
  deviceInfo: DeviceInfo | undefined
  healthError: boolean
  systemSettings: SystemSettings
  onSystemSettingsChange: (next: SystemSettings) => void
  settingsDisabled: boolean
  settingsError: string | null
}

const CPU_OFFLOAD_OPTIONS = [
  { value: 'off', label: 'offloadOff', description: 'offloadOffDesc' },
  { value: 'model', label: 'offloadModel', description: 'offloadModelDesc' },
  { value: 'group', label: 'offloadGroup', description: 'offloadGroupDesc' },
  { value: 'sequential', label: 'offloadSequential', description: 'offloadSequentialDesc' },
] as const satisfies ReadonlyArray<{ value: CpuOffloadMode; label: string; description: string }>

const PRECISION_SETTINGS = [
  { key: 'compute_dtype', label: 'computePrecision', description: 'computePrecisionDesc' },
  { key: 'vae_dtype', label: 'vaePrecision', description: 'vaePrecisionDesc' },
] as const

function SwitchSetting({
  id,
  label,
  checked,
  disabled,
  description,
  onCheckedChange,
  children,
}: {
  id: string
  label: string
  checked: boolean
  disabled: boolean
  description: ReactNode
  onCheckedChange: (checked: boolean) => void
  children?: ReactNode
}) {
  return (
    <section className="grid gap-1.5">
      <div className="flex items-center justify-between gap-2">
        <Label htmlFor={id} className="text-xs text-muted-foreground">
          {label}
        </Label>
        <Switch
          id={id}
          checked={checked}
          disabled={disabled}
          onCheckedChange={onCheckedChange}
        />
      </div>
      <p className="text-[11px] text-muted-foreground">{description}</p>
      {children}
    </section>
  )
}

export function SystemSettingsTab({
  catalog,
  deviceInfo,
  healthError,
  systemSettings,
  onSystemSettingsChange,
  settingsDisabled,
  settingsError,
}: SystemSettingsTabProps) {
  const { t, i18n } = useTranslation()
  const id = useId()
  const [confirmShutdown, setConfirmShutdown] = useState(false)
  const gcMutation = useMutation({ mutationFn: collectGarbage })
  const shutdownMutation = useMutation({
    mutationFn: shutdownServer,
    onSettled: () => setConfirmShutdown(false),
  })
  const resetShutdown = shutdownMutation.reset
  useEffect(() => {
    if (!healthError) resetShutdown()
  }, [healthError, resetShutdown])

  const gpuName = deviceInfo?.gpu
  const noTriton = deviceInfo?.triton === false
  const torchCompile = systemSettings.torch_compile && !noTriton
  let backendLabel = '—'
  if (deviceInfo?.cuda) {
    backendLabel = `CUDA ${deviceInfo.cuda}`
  } else if (deviceInfo?.hip) {
    backendLabel = `ROCm ${deviceInfo.hip}`
  } else if (deviceInfo?.xpu) {
    backendLabel = `XPU ${deviceInfo.xpu}`
  }

  const gpuOptions = [
    { value: 'auto', label: t('auto') },
    ...(deviceInfo?.gpus ?? []).map((g) => ({
      value: String(g.index),
      label: `${g.index}: ${g.name} (${(g.memory / 2 ** 30).toFixed(0)} GB${g.integrated ? `, ${t('integrated')}` : ''})`,
    })),
  ]

  const precisionItems: { value: Precision; label: string }[] = [
    { value: 'auto', label: t('auto') },
    { value: 'bf16', label: 'bf16' },
    { value: 'fp16', label: 'fp16' },
    { value: 'fp32', label: 'fp32' },
  ]

  const offloadItems = CPU_OFFLOAD_OPTIONS.map((opt) => ({
    value: opt.value,
    label: t(opt.label),
    description: t(opt.description),
  }))
  const activeOffload =
    offloadItems.find((opt) => opt.value === systemSettings.cpu_offload) ?? offloadItems[0]

  return (
    <>
      <GroupHeading>{t('interface')}</GroupHeading>
      <section className="grid gap-1.5">
        <Label htmlFor={`${id}-language`} className="text-xs text-muted-foreground">
          {t('language')}
        </Label>
        <Select
          value={i18n.resolvedLanguage ?? 'en'}
          items={LANGUAGES}
          onValueChange={(v) => {
            if (v) void i18n.changeLanguage(v)
          }}
        >
          <SelectTrigger id={`${id}-language`}>
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {LANGUAGES.map((opt) => (
              <SelectItem key={opt.value} value={opt.value}>
                {opt.label}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </section>

      <GroupHeading>{t('device')}</GroupHeading>
      <section className="grid gap-1.5">
        <Label htmlFor={`${id}-device`} className="text-xs text-muted-foreground">
          GPU
        </Label>
        <Select
          value={
            deviceInfo?.gpus.some((g) => g.index === systemSettings.device_index)
              ? String(systemSettings.device_index)
              : 'auto'
          }
          items={gpuOptions}
          disabled={settingsDisabled || !deviceInfo?.gpus.length}
          onValueChange={(v) => {
            if (!v) return
            onSystemSettingsChange({
              ...systemSettings,
              device_index: v === 'auto' ? null : Number(v),
            })
          }}
        >
          <SelectTrigger id={`${id}-device`}>
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {gpuOptions.map((opt) => (
              <SelectItem key={opt.value} value={opt.value}>
                {opt.label}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        <p className="text-[11px] text-muted-foreground">
          {t('gpuAutoDesc')}
        </p>
      </section>

      {PRECISION_SETTINGS.map(({ key, label, description }) => (
        <section key={key} className="grid gap-1.5">
          <Label htmlFor={`${id}-${key}`} className="text-xs text-muted-foreground">
            {t(label)}
          </Label>
          <Select
            value={systemSettings[key]}
            items={precisionItems}
            disabled={settingsDisabled}
            onValueChange={(v) => {
              if (v) onSystemSettingsChange({ ...systemSettings, [key]: v })
            }}
          >
            <SelectTrigger id={`${id}-${key}`}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {precisionItems.map((opt) => (
                <SelectItem key={opt.value} value={opt.value}>
                  {opt.label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <p className="text-[11px] text-muted-foreground">{t(description)}</p>
        </section>
      ))}

      <GroupHeading>{t('memory')}</GroupHeading>
      <section className="grid gap-1.5">
        <Label htmlFor={`${id}-cpu-offload`} className="text-xs text-muted-foreground">
          {t('cpuOffload')}
        </Label>
        <Select
          value={systemSettings.cpu_offload}
          items={offloadItems}
          disabled={settingsDisabled}
          onValueChange={(v) => {
            if (!v) return
            onSystemSettingsChange({
              ...systemSettings,
              cpu_offload: v as CpuOffloadMode,
            })
          }}
        >
          <SelectTrigger id={`${id}-cpu-offload`}>
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {offloadItems.map((opt) => (
              <SelectItem key={opt.value} value={opt.value}>
                {opt.label}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        <p className="text-[11px] text-muted-foreground">{activeOffload.description}</p>
      </section>

      <section className="grid gap-1.5">
        <div className="flex items-center justify-between gap-2">
          <Label htmlFor={`${id}-vae-tiling`} className="text-xs text-muted-foreground">
            {t('vaeTiling')}
          </Label>
          <Switch
            id={`${id}-vae-tiling`}
            aria-label={t('enableVaeTiling')}
            checked={systemSettings.vae_tiling}
            disabled={settingsDisabled}
            onCheckedChange={(checked) =>
              onSystemSettingsChange({ ...systemSettings, vae_tiling: checked })
            }
          />
        </div>
        <NumberField
          id={`${id}-vae-tile-size`}
          aria-label={t('vaeTiling')}
          min={256}
          max={2048}
          step={64}
          snapOnStep
          value={systemSettings.vae_tile_size}
          disabled={settingsDisabled || !systemSettings.vae_tiling}
          onValueCommitted={(v) => {
            const next = clampDimension(v ?? NaN, 64)
            if (next !== systemSettings.vae_tile_size) {
              onSystemSettingsChange({ ...systemSettings, vae_tile_size: next })
            }
          }}
          className="tabular-nums"
        />
        <p className="text-[11px] text-muted-foreground">
          {t('vaeTilingDesc')}
        </p>
      </section>

      <GroupHeading>{t('performance')}</GroupHeading>
      <SwitchSetting
        id={`${id}-torch-compile`}
        label="torch.compile"
        checked={torchCompile}
        disabled={settingsDisabled || noTriton}
        onCheckedChange={(checked) =>
          onSystemSettingsChange({ ...systemSettings, torch_compile: checked })
        }
        description={
          <>
            {t('torchCompileDesc')}
            {noTriton && t('tritonUnavailable')}
          </>
        }
      />

      <SwitchSetting
        id={`${id}-quant-matmul`}
        label="INT8 / FP8 Matmul"
        checked={torchCompile && systemSettings.quant_matmul}
        disabled={settingsDisabled || !torchCompile}
        onCheckedChange={(checked) =>
          onSystemSettingsChange({ ...systemSettings, quant_matmul: checked })
        }
        description={t('quantMatmulDesc')}
      />

      <SwitchSetting
        id={`${id}-lora-fuse`}
        label={t('fuseLora')}
        checked={systemSettings.lora_fuse}
        disabled={settingsDisabled}
        onCheckedChange={(checked) =>
          onSystemSettingsChange({ ...systemSettings, lora_fuse: checked })
        }
        description={t('fuseLoraDesc')}
      />

      <SwitchSetting
        id={`${id}-tunable-op`}
        label="TunableOp"
        checked={systemSettings.tunable_op}
        disabled={settingsDisabled}
        onCheckedChange={(checked) =>
          onSystemSettingsChange({ ...systemSettings, tunable_op: checked })
        }
        description={t('tunableOpDesc')}
      />

      <SwitchSetting
        id={`${id}-fast-safetensors`}
        label={t('fastLoading')}
        checked={systemSettings.fast_safetensors}
        disabled={settingsDisabled}
        onCheckedChange={(checked) =>
          onSystemSettingsChange({ ...systemSettings, fast_safetensors: checked })
        }
        description={t('fastLoadingDesc')}
      />

      <GroupHeading>{t('reproducibility')}</GroupHeading>
      <SwitchSetting
        id={`${id}-cpu-rng`}
        label={t('cpuRandom')}
        checked={systemSettings.cpu_rng}
        disabled={settingsDisabled}
        onCheckedChange={(checked) =>
          onSystemSettingsChange({ ...systemSettings, cpu_rng: checked })
        }
        description={t('cpuRandomDesc')}
      >
        {settingsError && <p className="text-[11px] text-destructive">{settingsError}</p>}
      </SwitchSetting>

      <GroupHeading>{t('system')}</GroupHeading>
      <section className="grid gap-1.5">
        <span className="text-xs text-muted-foreground">{t('systemInfo')}</span>
        <div className="grid gap-2 rounded-lg border border-border/70 bg-background/60 p-3 text-xs">
          <div className="flex items-center justify-between gap-3">
            <span className="text-muted-foreground">GPU</span>
            <span className="truncate font-medium">
              {gpuName ?? (healthError ? t('backendOffline') : t('none'))}
            </span>
          </div>
          <div className="flex items-center justify-between gap-3">
            <span className="text-muted-foreground">{t('backend')}</span>
            <span className="font-mono text-[11px]">{backendLabel}</span>
          </div>
          <div className="flex items-center justify-between gap-3">
            <span className="text-muted-foreground">PyTorch</span>
            <span className="truncate font-mono text-[11px]">{deviceInfo?.torch ?? '—'}</span>
          </div>
          <div className="grid gap-1 border-t border-border/60 pt-2">
            <span className="text-muted-foreground">{t('modelsFolder')}</span>
            <span className="font-mono text-[11px] break-all text-foreground/80">
              {catalog?.models_dir ?? '—'}
            </span>
          </div>
        </div>
      </section>

      <section className="grid gap-1.5">
        <span className="text-xs text-muted-foreground">{t('server')}</span>
        <div className="grid grid-cols-2 gap-1.5">
          <Button
            type="button"
            variant="outline"
            size="sm"
            className="h-9 desktop:h-8"
            disabled={gcMutation.isPending || shutdownMutation.isSuccess}
            onClick={() => gcMutation.mutate()}
            title={t('freeMemoryTitle')}
          >
            <Trash2 />
            {gcMutation.isPending ? t('freeing') : t('freeMemory')}
          </Button>
          <Button
            type="button"
            variant="destructive"
            size="sm"
            className="h-9 desktop:h-8"
            disabled={shutdownMutation.isPending || shutdownMutation.isSuccess}
            onClick={() => setConfirmShutdown(true)}
          >
            <Power />
            {t('shutDown')}
          </Button>
        </div>
        {gcMutation.isSuccess && !shutdownMutation.isSuccess && (
          <p className="text-[11px] text-muted-foreground">{t('memoryReleased')}</p>
        )}
        {shutdownMutation.isSuccess && (
          <p className="text-[11px] text-muted-foreground">{t('serverStopped')}</p>
        )}
        {(gcMutation.error ?? shutdownMutation.error) && (
          <p className="text-[11px] text-destructive">
            {String(gcMutation.error ?? shutdownMutation.error)}
          </p>
        )}
      </section>

      <AlertDialog
        open={confirmShutdown}
        onOpenChange={(open) => {
          if (!open && !shutdownMutation.isPending) setConfirmShutdown(false)
        }}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>{t('shutDownTitle')}</AlertDialogTitle>
            <AlertDialogDescription>{t('shutDownDesc')}</AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel disabled={shutdownMutation.isPending}>{t('cancel')}</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              disabled={shutdownMutation.isPending}
              onClick={() => shutdownMutation.mutate()}
            >
              {shutdownMutation.isPending ? t('shuttingDown') : t('shutDown')}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </>
  )
}
