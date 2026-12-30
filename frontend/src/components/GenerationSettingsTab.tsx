import type { ArchitectureInfo, ModelsCatalog } from '@/api/client'
import { BatchSection } from '@/components/settings/BatchSection'
import type { CacheCalibrationControl } from '@/components/settings/CacheCalibration'
import { CacheSection } from '@/components/settings/CacheSection'
import { DimensionsSection } from '@/components/settings/DimensionsSection'
import { ModelSection } from '@/components/settings/ModelSection'
import { SamplingSection } from '@/components/settings/SamplingSection'
import type { GenerationSettings } from '@/lib/generation'
import type { HighlightTarget } from '@/lib/utils'

interface GenerationSettingsTabProps {
  params: GenerationSettings
  onChange: <K extends keyof GenerationSettings>(k: K, v: GenerationSettings[K]) => void
  onSizeChange: (w: number, h: number) => void
  lockedRatio: number | null
  onLockedRatioChange: (ratio: number | null) => void
  catalog: ModelsCatalog | undefined
  onRefreshModels: () => void
  isRefreshingModels: boolean
  onArchitectureChange: (arch: ArchitectureInfo) => void
  onVariantChange: (variantId: string) => void
  onComponentChange: (slotKey: string, value: string) => void
  cacheCalibration: CacheCalibrationControl
  highlightedField: HighlightTarget
}

export function GenerationSettingsTab({
  params,
  onChange,
  onSizeChange,
  lockedRatio,
  onLockedRatioChange,
  catalog,
  onRefreshModels,
  isRefreshingModels,
  onArchitectureChange,
  onVariantChange,
  onComponentChange,
  cacheCalibration,
  highlightedField,
}: GenerationSettingsTabProps) {
  const activeArch = catalog?.architectures.find((a) => a.id === params.architecture)

  return (
    <>
      <ModelSection
        params={params}
        activeArch={activeArch}
        catalog={catalog}
        onRefreshModels={onRefreshModels}
        isRefreshingModels={isRefreshingModels}
        onArchitectureChange={onArchitectureChange}
        onVariantChange={onVariantChange}
        onComponentChange={onComponentChange}
        onChange={onChange}
        highlightedField={highlightedField}
      />

      <DimensionsSection
        params={params}
        activeArch={activeArch}
        lockedRatio={lockedRatio}
        onLockedRatioChange={onLockedRatioChange}
        onSizeChange={onSizeChange}
        onChange={onChange}
        highlightedField={highlightedField}
      />

      <SamplingSection
        params={params}
        activeArch={activeArch}
        onChange={onChange}
        highlightedField={highlightedField}
      />

      <CacheSection
        params={params}
        activeArch={activeArch}
        calibration={cacheCalibration}
        onChange={onChange}
        highlightedField={highlightedField}
      />

      <BatchSection
        params={params}
        onChange={onChange}
        highlightedField={highlightedField === 'all' ? null : highlightedField}
      />
    </>
  )
}
