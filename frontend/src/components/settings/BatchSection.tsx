import { useId, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import type { BatchSeedMode } from '@/api/client'
import { useProfileFieldMode } from '@/components/settings/profileFieldContext'
import {
  NumberSetting,
  ProfileFieldSlot,
  SelectSetting,
} from '@/components/settings/SettingsControls'
import { Collapsible, CollapsibleContent } from '@/components/ui/collapsible'
import { Label } from '@/components/ui/label'
import { Switch } from '@/components/ui/switch'
import { MAX_BATCH_COUNT, MAX_BATCH_SIZE, type GenerationSettings } from '@/lib/generation'
import { highlightClass, isFieldHighlighted, type HighlightTarget } from '@/lib/utils'

interface BatchSectionProps {
  params: GenerationSettings
  onChange: <K extends keyof GenerationSettings>(k: K, v: GenerationSettings[K]) => void
  highlightedField: HighlightTarget
}

export function BatchSection({ params, onChange, highlightedField }: BatchSectionProps) {
  const { t } = useTranslation()
  const id = useId()
  const profileMode = useProfileFieldMode()

  const batchSize = params.batch_size ?? 1
  const batchCount = params.batch_count ?? 1
  const seedMode: BatchSeedMode = params.batch_seed_mode ?? 'increment'
  const total = batchSize * batchCount
  const batchHighlighted = isFieldHighlighted(
    highlightedField,
    'batch',
    'batch_size',
    'batch_count',
    'batch_seed_mode',
  )

  const [open, setOpen] = useState(() => total > 1)
  const [prevHighlighted, setPrevHighlighted] = useState(false)
  const rememberedRef = useRef<{ batch_size: number; batch_count: number } | null>(null)

  if (batchHighlighted !== prevHighlighted) {
    setPrevHighlighted(batchHighlighted)
    if (batchHighlighted) setOpen(true)
  }
  if (total > 1 && !open) setOpen(true)

  const handleToggle = (checked: boolean) => {
    if (checked) {
      if (total <= 1 && rememberedRef.current) {
        onChange('batch_size', rememberedRef.current.batch_size)
        onChange('batch_count', rememberedRef.current.batch_count)
      }
      setOpen(true)
    } else {
      if (total > 1) {
        rememberedRef.current = { batch_size: batchSize, batch_count: batchCount }
        onChange('batch_size', 1)
        onChange('batch_count', 1)
      } else {
        rememberedRef.current = null
      }
      setOpen(false)
    }
  }

  const seedModeItems: ReadonlyArray<{ value: BatchSeedMode; label: string }> = [
    { value: 'increment', label: t('seedModeIncrement') },
    { value: 'random', label: t('seedModeRandom') },
  ]

  const fields = (
    <>
      <ProfileFieldSlot field="batch_size">
        <NumberSetting
          id={`${id}-batch-size`}
          label={t('batchSize')}
          hideLabel={profileMode}
          value={batchSize}
          min={1}
          max={MAX_BATCH_SIZE}
          step={1}
          className={highlightClass(highlightedField, 'batch', 'batch_size')}
          onChange={(v) => onChange('batch_size', Math.round(v))}
        />
      </ProfileFieldSlot>

      <ProfileFieldSlot field="batch_count">
        <NumberSetting
          id={`${id}-batch-count`}
          label={t('batchCount')}
          hideLabel={profileMode}
          value={batchCount}
          min={1}
          max={MAX_BATCH_COUNT}
          step={1}
          className={highlightClass(highlightedField, 'batch', 'batch_count')}
          onChange={(v) => onChange('batch_count', Math.round(v))}
        />
      </ProfileFieldSlot>

      <ProfileFieldSlot field="batch_seed_mode">
        <SelectSetting
          id={`${id}-batch-seed-mode`}
          label={t('batchSeedMode')}
          hideLabel={profileMode}
          value={seedMode}
          items={seedModeItems}
          disabled={!profileMode && total <= 1}
          className={highlightClass(highlightedField, 'batch', 'batch_seed_mode')}
          onValueChange={(v) => onChange('batch_seed_mode', v)}
        />
      </ProfileFieldSlot>
    </>
  )

  if (profileMode) return fields

  return (
    <Collapsible open={open} className="border-t pt-4">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <h2>
            <Label
              htmlFor={`${id}-batch-enabled`}
              className="cursor-pointer text-[11px] font-semibold tracking-wider text-muted-foreground/80 uppercase"
            >
              {t('batch')}
            </Label>
          </h2>
          {open && total > 1 && (
            <span className="text-[11px] font-medium text-primary tabular-nums">
              {t('batchTotalImages', { count: total })}
            </span>
          )}
        </div>
        <Switch
          id={`${id}-batch-enabled`}
          checked={open}
          onCheckedChange={handleToggle}
        />
      </div>
      {/* -mx-2/px-2/pb-2 leave room for the highlight ring the overflow clip would cut off */}
      <CollapsibleContent className="-mx-2 h-(--collapsible-panel-height) overflow-hidden px-2 transition-[height] duration-200 data-ending-style:h-0 data-starting-style:h-0">
        <div className="grid gap-5 pt-3 pb-2">{fields}</div>
      </CollapsibleContent>
    </Collapsible>
  )
}
