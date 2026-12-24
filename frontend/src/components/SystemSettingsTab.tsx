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
  type HealthInfo,
  type ModelsCatalog,
  type SystemSettings,
} from '@/api/client'
import { HEALTH_KEY, SETTINGS_KEY } from '@/api/queryKeys'
import { GroupHeading, SelectSetting } from '@/components/settings/SettingsControls'
import { SystemSettingsFields } from '@/components/settings/SystemSettingsFields'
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
import { LANGUAGES } from '@/i18n'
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
  int8_attention: false,
  lora_fuse: false,
  tunable_op: false,
  fast_safetensors: true,
  cpu_rng: true,
}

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
    mutationFn: ({ next }: { next: SystemSettings; field: keyof SystemSettings }) =>
      updateSettings(next),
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
      ? settingsMutation.variables.next
      : (settingsQuery.data ?? DEFAULT_SYSTEM_SETTINGS)
  const settingsDisabled =
    settingsQuery.isLoading || settingsQuery.isError || settingsMutation.isPending

  const saveSetting = <K extends keyof SystemSettings>(field: K, value: SystemSettings[K]) =>
    settingsMutation.mutate({ next: { ...systemSettings, [field]: value }, field })

  const mutationError = settingsMutation.isError ? String(settingsMutation.error) : null
  const failedField = settingsMutation.isError ? settingsMutation.variables?.field : null
  const fieldError = (field: keyof SystemSettings) => (failedField === field ? mutationError : null)

  const backendVersion = deviceInfo?.version
  const gpuName = deviceInfo?.gpu
  let backendLabel = '—'
  if (deviceInfo?.cuda) {
    backendLabel = `CUDA ${deviceInfo.cuda}`
  } else if (deviceInfo?.hip) {
    backendLabel = `ROCm ${deviceInfo.hip}`
  } else if (deviceInfo?.xpu) {
    backendLabel = `XPU ${deviceInfo.xpu}`
  }

  return (
    <>
      {settingsQuery.isError && (
        <p
          role="alert"
          className="rounded-lg border border-destructive/30 bg-destructive/10 px-3 py-2 text-[11px] break-words text-destructive"
        >
          {String(settingsQuery.error)}
        </p>
      )}
      <GroupHeading>{t('interface')}</GroupHeading>
      <SelectSetting
        id={`${id}-language`}
        label={t('language')}
        value={i18n.resolvedLanguage ?? 'en'}
        items={LANGUAGES}
        onValueChange={(v) => void i18n.changeLanguage(v)}
      />

      <SystemSettingsFields
        settings={systemSettings}
        onChange={saveSetting}
        deviceInfo={deviceInfo}
        disabled={settingsDisabled}
        fieldError={fieldError}
      />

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
          <p role="alert" className="text-[11px] break-words text-destructive">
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
