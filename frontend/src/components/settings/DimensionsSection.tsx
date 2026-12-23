import { ArrowLeftRight, Link2, Unlink2 } from 'lucide-react'
import { useId, useState } from 'react'
import { useTranslation } from 'react-i18next'
import type { ArchitectureInfo } from '@/api/client'
import { useProfileFieldMode } from '@/components/settings/profileFieldContext'
import { GroupHeading, ProfileFieldSlot } from '@/components/settings/SettingsControls'
import { Button } from '@/components/ui/button'
import { Label } from '@/components/ui/label'
import { NumberField } from '@/components/ui/number-field'
import { Toggle } from '@/components/ui/toggle'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'
import {
  sizePresetsForOrientation,
  clampDimension,
  lockedDimensionBounds,
  matchesSizePreset,
  MAX_DIM,
  MIN_DIM,
  resolveAspectRatio,
  scaleLockedDimensions,
  type GenerationSettings,
  type Orientation,
} from '@/lib/generation'
import { cn, highlightClass, type HighlightTarget } from '@/lib/utils'

const ASPECT_ICON_BOX = 20
const ASPECT_ICON_BASE = 13
const ASPECT_ICON_MAX = 17

const round1 = (n: number) => Math.round(n * 10) / 10

function AspectRatioIcon({
  width,
  height,
  active,
  className,
}: {
  width: number
  height: number
  active: boolean
  className?: string
}) {
  const ratio = width > 0 && height > 0 ? width / height : 1
  const root = Math.sqrt(ratio)
  let rectW = ASPECT_ICON_BASE * root
  let rectH = ASPECT_ICON_BASE / root
  const maxDim = Math.max(rectW, rectH)
  if (maxDim > ASPECT_ICON_MAX) {
    const scale = ASPECT_ICON_MAX / maxDim
    rectW *= scale
    rectH *= scale
  }
  const w = round1(rectW)
  const h = round1(rectH)
  const x = round1((ASPECT_ICON_BOX - w) / 2)
  const y = round1((ASPECT_ICON_BOX - h) / 2)

  return (
    <svg
      viewBox={`0 0 ${ASPECT_ICON_BOX} ${ASPECT_ICON_BOX}`}
      fill="none"
      aria-hidden="true"
      className={cn('size-5 shrink-0', className)}
    >
      <rect
        x={x}
        y={y}
        width={w}
        height={h}
        rx={2}
        fill="currentColor"
        fillOpacity={active ? 0.16 : 0.08}
        stroke="currentColor"
        strokeWidth={1.5}
      />
    </svg>
  )
}

function orientationFor(width: number, height: number, fallback: Orientation): Orientation {
  if (width > height) return 'landscape'
  if (height > width) return 'portrait'
  return fallback
}

interface DimensionsSectionProps {
  params: GenerationSettings
  activeArch: ArchitectureInfo | undefined
  lockedRatio: number | null
  onLockedRatioChange: (ratio: number | null) => void
  onSizeChange: (w: number, h: number) => void
  onChange: <K extends keyof GenerationSettings>(k: K, v: GenerationSettings[K]) => void
  highlightedField: HighlightTarget
}

export function DimensionsSection({
  params,
  activeArch,
  lockedRatio,
  onLockedRatioChange,
  onSizeChange,
  onChange,
  highlightedField,
}: DimensionsSectionProps) {
  const { t } = useTranslation()
  const id = useId()
  const profileMode = useProfileFieldMode()
  const dimMultiple = activeArch?.dimension_multiple ?? 8
  const dimBounds = lockedRatio !== null ? lockedDimensionBounds(lockedRatio, dimMultiple) : null
  const megapixels = ((params.width * params.height) / 1_000_000).toFixed(2)
  const [preferredOrientation, setPreferredOrientation] = useState<Orientation>('portrait')
  const orientation = orientationFor(params.width, params.height, preferredOrientation)
  const orientationPresets = sizePresetsForOrientation(orientation)
  const activePreset =
    orientationPresets.find((p) => matchesSizePreset(p, params.width, params.height, dimMultiple)) ??
    null

  const handleOrientationChange = (next: Orientation) => {
    setPreferredOrientation(next)
    if (
      (next === 'landscape' && params.width < params.height) ||
      (next === 'portrait' && params.width > params.height)
    ) {
      onSizeChange(params.height, params.width)
      if (lockedRatio !== null) onLockedRatioChange(1 / lockedRatio)
    }
  }

  const handleDimensionChange = (axis: 'width' | 'height', value: number | null) => {
    if (value === null) return
    if (params.width !== params.height) setPreferredOrientation(orientation)
    if (lockedRatio !== null) {
      const next = scaleLockedDimensions(axis, value, lockedRatio, dimMultiple)
      onSizeChange(next.width, next.height)
    } else {
      onChange(axis, value)
    }
  }

  const handleDimensionCommit = (axis: 'width' | 'height', value: number | null) => {
    if (params.width !== params.height) setPreferredOrientation(orientation)
    if (lockedRatio !== null) {
      const next = scaleLockedDimensions(axis, value ?? NaN, lockedRatio, dimMultiple)
      onSizeChange(next.width, next.height)
    } else {
      onChange(axis, clampDimension(value ?? NaN, dimMultiple))
    }
  }

  return (
    <>
      {!profileMode && <GroupHeading>{t('image')}</GroupHeading>}
      <ProfileFieldSlot field="dimensions">
        <section className={cn('grid gap-2.5', highlightClass(highlightedField, 'dimensions'))}>
          <div className="grid gap-1.5">
            <div className="flex items-center justify-between gap-2">
              <Label className="text-xs text-muted-foreground">{t('dimensions')}</Label>
              <span className="text-[11px] text-muted-foreground tabular-nums">{megapixels} MP</span>
            </div>

            <ToggleGroup
              aria-label={t('orientation')}
              variant="outline"
              size="sm"
              spacing={1.5}
              value={[orientation]}
              onValueChange={(v) => {
                const next = v[0] as Orientation | undefined
                if (next) handleOrientationChange(next)
              }}
              className="grid w-full grid-cols-2"
            >
              {(
                [
                  ['portrait', t('portrait'), 2, 3],
                  ['landscape', t('landscape'), 3, 2],
                ] as const
              ).map(([value, label, w, h]) => (
                <ToggleGroupItem
                  key={value}
                  value={value}
                  className="group/preset h-9 gap-1.5 text-xs aria-pressed:border-primary/50 aria-pressed:bg-secondary aria-pressed:font-semibold desktop:h-7"
                >
                  <AspectRatioIcon
                    width={w}
                    height={h}
                    active={orientation === value}
                    className="size-4 text-muted-foreground transition-colors group-hover/preset:text-foreground group-aria-pressed/preset:text-foreground"
                  />
                  <span>{label}</span>
                </ToggleGroupItem>
              ))}
            </ToggleGroup>

            <ToggleGroup
              aria-label={t('sizePresets')}
              variant="outline"
              size="sm"
              spacing={1.5}
              value={activePreset ? [activePreset.label] : []}
              onValueChange={(v) => {
                const preset =
                  orientationPresets.find((p) => p.label === v[0]) ??
                  (v.length === 0 ? activePreset : null)
                if (preset) {
                  setPreferredOrientation(orientation)
                  onSizeChange(preset.w, preset.h)
                  onLockedRatioChange(preset.ratio)
                }
              }}
              className="grid w-full grid-cols-4"
            >
              {orientationPresets.map((preset) => {
                const active = activePreset?.label === preset.label
                return (
                  <ToggleGroupItem
                    key={preset.label}
                    value={preset.label}
                    title={`${preset.w} × ${preset.h}`}
                    className="group/preset h-auto flex-col gap-1 px-1 py-1.5 text-[11px] leading-none tabular-nums aria-pressed:border-primary/50 aria-pressed:bg-secondary aria-pressed:font-semibold"
                  >
                    <AspectRatioIcon
                      width={preset.w}
                      height={preset.h}
                      active={active}
                      className="text-muted-foreground transition-colors group-hover/preset:text-foreground group-aria-pressed/preset:text-foreground"
                    />
                    <span>{preset.label}</span>
                  </ToggleGroupItem>
                )
              })}
            </ToggleGroup>
          </div>

          <div className="flex items-end gap-1.5">
            <div className="grid flex-1 gap-1">
              <Label htmlFor={`${id}-width`} className="text-[11px] text-muted-foreground">
                {t('width')}
              </Label>
              <NumberField
                id={`${id}-width`}
                min={dimBounds?.minWidth ?? MIN_DIM}
                max={dimBounds?.maxWidth ?? MAX_DIM}
                step={dimMultiple}
                largeStep={64}
                snapOnStep
                value={params.width}
                onValueChange={(v) => handleDimensionChange('width', v)}
                onValueCommitted={(v) => handleDimensionCommit('width', v)}
                className="tabular-nums"
              />
            </div>

            <Button
              type="button"
              variant="ghost"
              size="icon"
              onClick={() => {
                setPreferredOrientation(
                  orientationFor(params.height, params.width, preferredOrientation),
                )
                onSizeChange(params.height, params.width)
                if (lockedRatio !== null) onLockedRatioChange(1 / lockedRatio)
              }}
              title={t('swapSize')}
              aria-label={t('swapSize')}
              className="size-9 shrink-0 text-muted-foreground desktop:size-8"
            >
              <ArrowLeftRight />
            </Button>

            <div className="grid flex-1 gap-1">
              <Label htmlFor={`${id}-height`} className="text-[11px] text-muted-foreground">
                {t('height')}
              </Label>
              <NumberField
                id={`${id}-height`}
                min={dimBounds?.minHeight ?? MIN_DIM}
                max={dimBounds?.maxHeight ?? MAX_DIM}
                step={dimMultiple}
                largeStep={64}
                snapOnStep
                value={params.height}
                onValueChange={(v) => handleDimensionChange('height', v)}
                onValueCommitted={(v) => handleDimensionCommit('height', v)}
                className="tabular-nums"
              />
            </div>

            <Toggle
              variant="default"
              size="default"
              pressed={lockedRatio !== null}
              onPressedChange={(pressed) => {
                onLockedRatioChange(
                  pressed ? resolveAspectRatio(params.width, params.height, dimMultiple) : null,
                )
              }}
              title={lockedRatio !== null ? t('unlockAspectRatio') : t('lockAspectRatio')}
              aria-label={t('lockAspectRatio')}
              className="size-9 min-w-0 shrink-0 border border-transparent p-0 text-muted-foreground aria-pressed:border-primary/50 aria-pressed:bg-secondary aria-pressed:text-foreground desktop:size-8"
            >
              {lockedRatio !== null ? <Link2 /> : <Unlink2 />}
            </Toggle>
          </div>
        </section>
      </ProfileFieldSlot>
    </>
  )
}
