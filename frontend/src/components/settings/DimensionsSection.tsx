import { ArrowLeftRight, Lock, LockOpen } from 'lucide-react'
import { useId } from 'react'
import { useTranslation } from 'react-i18next'
import type { ArchitectureInfo } from '@/api/client'
import { GroupHeading } from '@/components/settings/SettingsControls'
import { Button } from '@/components/ui/button'
import { Label } from '@/components/ui/label'
import { NumberField } from '@/components/ui/number-field'
import { Toggle } from '@/components/ui/toggle'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'
import {
  SIZE_PRESETS,
  clampDimension,
  lockedDimensionBounds,
  matchesSizePreset,
  MAX_DIM,
  MIN_DIM,
  resolveAspectRatio,
  scaleLockedDimensions,
  type GenerationSettings,
} from '@/lib/generation'
import { cn, highlightClass } from '@/lib/utils'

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

interface DimensionsSectionProps {
  params: GenerationSettings
  activeArch: ArchitectureInfo | undefined
  lockedRatio: number | null
  onLockedRatioChange: (ratio: number | null) => void
  onSizeChange: (w: number, h: number) => void
  onChange: <K extends keyof GenerationSettings>(k: K, v: GenerationSettings[K]) => void
  highlightedField: string | null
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
  const dimMultiple = activeArch?.dimension_multiple ?? 8
  const dimBounds = lockedRatio !== null ? lockedDimensionBounds(lockedRatio, dimMultiple) : null
  const activePreset =
    SIZE_PRESETS.find((p) => matchesSizePreset(p, params.width, params.height, dimMultiple)) ?? null

  const handleDimensionChange = (axis: 'width' | 'height', value: number | null) => {
    if (value === null) return
    if (lockedRatio !== null) {
      const next = scaleLockedDimensions(axis, value, lockedRatio, dimMultiple)
      onSizeChange(next.width, next.height)
    } else {
      onChange(axis, value)
    }
  }

  const handleDimensionCommit = (axis: 'width' | 'height', value: number | null) => {
    if (lockedRatio !== null) {
      const next = scaleLockedDimensions(axis, value ?? NaN, lockedRatio, dimMultiple)
      onSizeChange(next.width, next.height)
    } else {
      onChange(axis, clampDimension(value ?? NaN, dimMultiple))
    }
  }

  return (
    <>
      <GroupHeading>{t('image')}</GroupHeading>
      <section className={cn('grid gap-2.5', highlightClass(highlightedField, 'size'))}>
        <div className="grid gap-0.5">
          <div className="flex items-center justify-between gap-2">
            <Label className="text-xs text-muted-foreground">{t('dimensions')}</Label>
            <div className="flex items-center gap-1">
              <span className="text-[11px] text-muted-foreground tabular-nums">
                {params.width} × {params.height}
              </span>
              <Toggle
                variant="default"
                size="sm"
                pressed={lockedRatio !== null}
                onPressedChange={(pressed) => {
                  onLockedRatioChange(
                    pressed ? resolveAspectRatio(params.width, params.height, dimMultiple) : null,
                  )
                }}
                title={lockedRatio !== null ? t('unlockAspectRatio') : t('lockAspectRatio')}
                aria-label={t('lockAspectRatio')}
                className="size-9 min-w-0 rounded-[min(var(--radius-md),10px)] border border-transparent p-0 text-muted-foreground aria-pressed:border-primary/50 aria-pressed:bg-secondary aria-pressed:text-foreground"
              >
                {lockedRatio !== null ? <Lock className="size-3" /> : <LockOpen className="size-3" />}
              </Toggle>
            </div>
          </div>

          <ToggleGroup
            aria-label={t('sizePresets')}
            variant="outline"
            size="sm"
            spacing={1.5}
            value={activePreset ? [activePreset.label] : []}
            onValueChange={(v) => {
              const preset =
                SIZE_PRESETS.find((p) => p.label === v[0]) ?? (v.length === 0 ? activePreset : null)
              if (preset) {
                onSizeChange(preset.w, preset.h)
                if (lockedRatio !== null) onLockedRatioChange(preset.ratio)
              }
            }}
            className="grid w-full grid-cols-3"
          >
            {SIZE_PRESETS.map((preset) => {
              const active = activePreset?.label === preset.label
              return (
                <ToggleGroupItem
                  key={preset.label}
                  value={preset.label}
                  title={`${preset.w} × ${preset.h}`}
                  className="group/preset h-auto flex-col gap-1 py-1.5 text-[11px] leading-none tabular-nums aria-pressed:border-primary/50 aria-pressed:bg-secondary aria-pressed:font-semibold"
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
            size="icon-sm"
            onClick={() => {
              onSizeChange(params.height, params.width)
              if (lockedRatio !== null) onLockedRatioChange(1 / lockedRatio)
            }}
            title={t('swapSize')}
            aria-label={t('swapSize')}
            className="size-9 shrink-0 desktop:mb-0.5 desktop:size-7"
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
        </div>
      </section>
    </>
  )
}
