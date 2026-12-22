import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Power, Trash2 } from 'lucide-react'
import { useEffect, useId, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { version as frontendVersion } from '../../package.json'
import {
  collectGarbage,
  getSettings,
  shutdownServer,
  updateSettings,
  type CpuOffloadMode,
  type HealthInfo,
  type ModelsCatalog,
  type Precision,
  type SystemSettings,
} from '@/api/client'
import { HEALTH_KEY, SETTINGS_KEY } from '@/api/queryKeys'
import {
  GroupHeading,
  SelectSetting,
  SwitchSetting,
} from '@/components/settings/SettingsControls'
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
import { Switch } from '@/components/ui/switch'
import { LANGUAGES } from '@/i18n'
import { clampDimension } from '@/lib/generation'
import { cn } from '@/lib/utils'

interface SystemSettingsTabProps {
  catalog: ModelsCatalog | undefined
  deviceInfo: HealthInfo | undefined
  serverOffline: boolean
}

const DEFAULT_SYSTEM_SETTINGS: SystemSettings = {
  compute_dtype: 'auto',
  vae_dtype: 'auto',
  cpu_offload: 'model',
  vae_tiling: true,
  vae_tile_size: 512,
  torch_compile: false,
  quant_matmul: false,
  lora_fuse: false,
  tunable_op: false,
  fast_safetensors: true,
  cpu_rng: true,
}

const CPU_OFFLOAD_OPTIONS = [
  { value: 'off', label: 'offloadOff', description: 'offloadOffDesc' },
  { value: 'model', label: 'offloadModel', description: 'offloadModelDesc' },
  { value: 'streaming', label: 'offloadStreaming', description: 'offloadStreamingDesc' },
  { value: 'sequential', label: 'offloadSequential', description: 'offloadSequentialDesc' },
] as const satisfies ReadonlyArray<{ value: CpuOffloadMode; label: string; description: string }>

const PRECISION_SETTINGS = [
  { key: 'compute_dtype', label: 'computePrecision', description: 'computePrecisionDesc' },
  { key: 'vae_dtype', label: 'vaePrecision', description: 'vaePrecisionDesc' },
] as const

export function SystemSettingsTab({
  catalog,
  deviceInfo,
  serverOffline,
}: SystemSettingsTabProps) {
  const { t, i18n } = useTranslation()
  const qc = useQueryClient()
  const id = useId()
  const [confirmShutdown, setConfirmShutdown] = useState(false)

  // /api/events keeps settings fresh; no refetch on window focus
  const settingsQuery = useQuery({ queryKey: SETTINGS_KEY, queryFn: getSettings, staleTime: Infinity })
  const settingsMutation = useMutation({
    mutationFn: updateSettings,
    onSuccess: (saved) => {
      qc.setQueryData(SETTINGS_KEY, saved)
      void qc.invalidateQueries({ queryKey: HEALTH_KEY }) // the GPU in use follows device_index
    },
  })
  const gcMutation = useMutation({ mutationFn: collectGarbage })
  const shutdownMutation = useMutation({
    mutationFn: shutdownServer,
    onSettled: () => setConfirmShutdown(false),
  })
  const resetShutdown = shutdownMutation.reset
  useEffect(() => {
    if (!serverOffline) resetShutdown()
  }, [serverOffline, resetShutdown])

  const systemSettings: SystemSettings =
    settingsMutation.isPending && settingsMutation.variables
      ? settingsMutation.variables
      : (settingsQuery.data ?? DEFAULT_SYSTEM_SETTINGS)
  const settingsDisabled =
    settingsQuery.isLoading || settingsQuery.isError || settingsMutation.isPending
  let settingsError: string | null = null
  if (settingsMutation.isError) settingsError = String(settingsMutation.error)
  else if (settingsQuery.isError) settingsError = String(settingsQuery.error)

  const saveSettings = (next: SystemSettings) => settingsMutation.mutate(next)

  const backendVersion = deviceInfo?.version
  const gpuName = deviceInfo?.gpu
  const noTriton = deviceInfo?.triton === false
  const torchCompile = systemSettings.torch_compile && !noTriton
  const canQuantMatmul = torchCompile || deviceInfo?.fused_matmul !== false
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
      <SelectSetting
        id={`${id}-language`}
        label={t('language')}
        value={i18n.resolvedLanguage ?? 'en'}
        items={LANGUAGES}
        onValueChange={(v) => void i18n.changeLanguage(v)}
      />

      <GroupHeading>{t('device')}</GroupHeading>
      <SelectSetting
        id={`${id}-device`}
        label="GPU"
        value={
          deviceInfo?.gpus.some((g) => g.index === systemSettings.device_index)
            ? String(systemSettings.device_index)
            : 'auto'
        }
        items={gpuOptions}
        disabled={settingsDisabled || !deviceInfo?.gpus.length}
        description={t('gpuAutoDesc')}
        onValueChange={(v) =>
          saveSettings({
            ...systemSettings,
            device_index: v === 'auto' ? null : Number(v),
          })
        }
      />

      {PRECISION_SETTINGS.map(({ key, label, description }) => (
        <SelectSetting
          key={key}
          id={`${id}-${key}`}
          label={t(label)}
          value={systemSettings[key]}
          items={precisionItems}
          disabled={settingsDisabled}
          description={t(description)}
          onValueChange={(v) => saveSettings({ ...systemSettings, [key]: v })}
        />
      ))}

      <GroupHeading>{t('memory')}</GroupHeading>
      <SelectSetting
        id={`${id}-cpu-offload`}
        label={t('cpuOffload')}
        value={systemSettings.cpu_offload}
        items={offloadItems}
        disabled={settingsDisabled}
        description={activeOffload.description}
        onValueChange={(v) => saveSettings({ ...systemSettings, cpu_offload: v })}
      />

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
              saveSettings({ ...systemSettings, vae_tiling: checked })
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
              saveSettings({ ...systemSettings, vae_tile_size: next })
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
          saveSettings({ ...systemSettings, torch_compile: checked })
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
        label={t('quantMatmul')}
        checked={canQuantMatmul && systemSettings.quant_matmul}
        disabled={settingsDisabled || !canQuantMatmul}
        onCheckedChange={(checked) =>
          saveSettings({ ...systemSettings, quant_matmul: checked })
        }
        description={t('quantMatmulDesc')}
      />

      <SwitchSetting
        id={`${id}-lora-fuse`}
        label={t('fuseLora')}
        checked={systemSettings.lora_fuse}
        disabled={settingsDisabled}
        onCheckedChange={(checked) =>
          saveSettings({ ...systemSettings, lora_fuse: checked })
        }
        description={t('fuseLoraDesc')}
      />

      <SwitchSetting
        id={`${id}-tunable-op`}
        label="TunableOp"
        checked={systemSettings.tunable_op}
        disabled={settingsDisabled}
        onCheckedChange={(checked) =>
          saveSettings({ ...systemSettings, tunable_op: checked })
        }
        description={t('tunableOpDesc')}
      />

      <SwitchSetting
        id={`${id}-fast-safetensors`}
        label={t('fastLoading')}
        checked={systemSettings.fast_safetensors}
        disabled={settingsDisabled}
        onCheckedChange={(checked) =>
          saveSettings({ ...systemSettings, fast_safetensors: checked })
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
          saveSettings({ ...systemSettings, cpu_rng: checked })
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
              {gpuName ?? (serverOffline ? t('backendOffline') : t('none'))}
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
          <div className="flex items-center justify-between gap-3">
            <span className="text-muted-foreground">{t('frontendVersion')}</span>
            <span className="font-mono text-[11px] tabular-nums">{frontendVersion}</span>
          </div>
          <div className="flex items-center justify-between gap-3">
            <span className="text-muted-foreground">{t('backendVersion')}</span>
            <span
              className={cn(
                'font-mono text-[11px] tabular-nums',
                backendVersion &&
                  backendVersion !== frontendVersion &&
                  'text-amber-600 dark:text-amber-400',
              )}
            >
              {backendVersion ?? '—'}
            </span>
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
