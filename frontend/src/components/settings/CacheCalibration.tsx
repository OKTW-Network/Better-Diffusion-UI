import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Gauge, Loader2 } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import { deleteModelCalibration, getModelLibrary, type ModelEntry } from '@/api/client'
import { replaceEntry } from '@/api/events'
import { LIBRARY_KEY } from '@/api/queryKeys'
import { AdvancedOptions } from '@/components/settings/SettingsControls'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'

export interface CacheCalibrationControl {
  run: () => void
  running: boolean
  disabled: boolean
}

interface CacheCalibrationProps {
  folder: string
  name: string
  control: CacheCalibrationControl
}

/** Fits the cache's built-in constants to the selected model instead. */
export function CacheCalibration({ folder, name, control }: CacheCalibrationProps) {
  const { t } = useTranslation()
  const qc = useQueryClient()
  const library = useQuery({ queryKey: LIBRARY_KEY, queryFn: getModelLibrary })
  const entry = library.data?.find((e) => e.folder === folder && e.name === name)
  const steps = entry?.meta.calibration?.steps
  const reset = useMutation({
    mutationFn: deleteModelCalibration,
    onSuccess: (changed) =>
      qc.setQueryData<ModelEntry[]>(LIBRARY_KEY, (list) => replaceEntry(list, changed)),
  })

  return (
    <AdvancedOptions changed={steps ? 1 : 0} forceOpen={false}>
      <section className="grid gap-1.5">
        <div className="flex items-center justify-between gap-2 text-xs text-muted-foreground">
          {t('cacheCalibration')}
          {library.data && (
            <span
              className={cn(
                'rounded-md px-1.5 py-0.5 text-[11px] leading-tight font-semibold',
                steps ? 'bg-primary/12 text-primary' : 'bg-muted text-foreground/85',
              )}
            >
              {steps ? t('cacheCalibrated', { n: steps }) : t('cacheCalibrationBuiltIn')}
            </span>
          )}
        </div>
        <div className="flex flex-wrap gap-2">
          <Button type="button" variant="outline" size="sm" disabled={control.disabled || !name} onClick={control.run}>
            {control.running ? <Loader2 className="animate-spin" /> : <Gauge />}
            {t(control.running ? 'cacheCalibrating' : 'cacheCalibrate')}
          </Button>
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={!steps || control.disabled || reset.isPending}
            onClick={() => entry && reset.mutate(entry)}
          >
            {t('cacheCalibrationReset')}
          </Button>
        </div>
        <p className="text-[11px] text-muted-foreground">{t('cacheCalibrateDesc')}</p>
        {reset.error && (
          <p role="alert" className="text-[11px] break-words text-destructive">
            {String(reset.error)}
          </p>
        )}
      </section>
    </AdvancedOptions>
  )
}
