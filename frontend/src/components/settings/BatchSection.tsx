import { useId } from 'react'
import { useTranslation } from 'react-i18next'
import type { BatchSeedMode } from '@/api/client'
import { useProfileFieldMode } from '@/components/settings/profileFieldContext'
import {
  GroupHeading,
  NumberSetting,
  ProfileFieldSlot,
  SelectSetting,
} from '@/components/settings/SettingsControls'
import { MAX_BATCH_COUNT, MAX_BATCH_SIZE, type GenerationSettings } from '@/lib/generation'
import { highlightClass, type HighlightTarget } from '@/lib/utils'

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

  const seedModeItems: ReadonlyArray<{ value: BatchSeedMode; label: string }> = [
    { value: 'increment', label: t('seedModeIncrement') },
    { value: 'random', label: t('seedModeRandom') },
  ]

  return (
    <>
      {!profileMode && (
        <GroupHeading>
          <span className="flex items-center justify-between gap-2">
            <span>{t('batch')}</span>
            {total > 1 && (
              <span className="text-[11px] font-medium tracking-normal text-primary normal-case tabular-nums">
                {t('batchTotalImages', { count: total })}
              </span>
            )}
          </span>
        </GroupHeading>
      )}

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
}
