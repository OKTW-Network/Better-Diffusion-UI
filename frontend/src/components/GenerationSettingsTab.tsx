import { useId, useState, type ReactNode } from 'react'
import { ArrowLeftRight, ChevronDown, Dices, Lock, LockOpen, RefreshCw, X } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import type {
  ArchitectureInfo,
  LoraRef,
  ModelsCatalog,
  SamplingOptions,
} from '@/api/client'
import type { GenerationSettings } from '@/types'
import { Button } from '@/components/ui/button'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { NumberField } from '@/components/ui/number-field'
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectGroupLabel,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { Slider } from '@/components/ui/slider'
import { Toggle } from '@/components/ui/toggle'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'
import {
  availableSamplers,
  availableSchedules,
  clampDimension,
  clampSeed,
  cn,
  lockedDimensionBounds,
  scaleLockedDimensions,
} from '@/lib/utils'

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
  onComponentChange: (slotKey: string, value: string) => void
  highlightedField: string | null
}

const SIZE_PRESETS: Array<{ label: string; w: number; h: number; ratio: number }> = [
  { label: '1:1', w: 1024, h: 1024, ratio: 1 },
  { label: '2:3', w: 832, h: 1216, ratio: 2 / 3 },
  { label: '3:2', w: 1216, h: 832, ratio: 3 / 2 },
  { label: '3:4', w: 896, h: 1152, ratio: 3 / 4 },
  { label: '9:16', w: 768, h: 1344, ratio: 9 / 16 },
  { label: '16:9', w: 1344, h: 768, ratio: 16 / 9 },
]

function matchesPreset(
  preset: (typeof SIZE_PRESETS)[number],
  width: number,
  height: number,
  multiple: number,
): boolean {
  if (width <= 0 || height <= 0) return false
  return [preset.w / preset.h, preset.ratio].some(
    (r) =>
      Math.round(width / r / multiple) * multiple === height ||
      Math.round((height * r) / multiple) * multiple === width,
  )
}

const ASPECT_ICON_BOX = 20
const ASPECT_ICON_BASE = 13
const ASPECT_ICON_MAX = 17

const round1 = (n: number) => Math.round(n * 10) / 10
const first = (v: number | readonly number[]) => (typeof v === 'number' ? v : v[0])

const MODEL_ADVANCED_KEYS = ['clip_skip', 'prediction'] as const
const SAMPLING_ADVANCED_KEYS = [
  'cfg_rescale',
  'shift',
  'skip_layers',
  'slg_layers',
  'slg_scale',
  'skip_layer_start',
  'skip_layer_stop',
] as const

const parseLayers = (text: string, max: number) => [
  ...new Set(
    text
      .split(/[\s,]+/)
      .filter(Boolean)
      .map(Number)
      .filter((n) => Number.isInteger(n) && n >= 0 && n < max),
  ),
]

export function GroupHeading({ children }: { children: ReactNode }) {
  return (
    <h2 className="-mb-2 border-t pt-4 text-[11px] font-semibold tracking-wider text-muted-foreground/80 uppercase first:border-t-0 first:pt-0">
      {children}
    </h2>
  )
}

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

function NumberSetting({
  id,
  label,
  value,
  min,
  max,
  step,
  sliderMax = max,
  description,
  disabled = false,
  className,
  onChange,
}: {
  id: string
  label: string
  value: number
  min: number
  max: number
  step: number
  sliderMax?: number
  description?: string
  disabled?: boolean
  className?: string
  onChange: (v: number) => void
}) {
  return (
    <section className={cn('grid gap-1.5', className)}>
      <Label htmlFor={id} className="text-xs text-muted-foreground">
        {label}
      </Label>
      <div className="flex items-center gap-2">
        <Slider
          aria-label={label}
          min={min}
          max={sliderMax}
          step={step}
          disabled={disabled}
          value={[Math.min(sliderMax, Math.max(min, value))]}
          onValueChange={(v) => onChange(first(v))}
          className="mr-1 flex-1"
        />
        <NumberField
          id={id}
          min={min}
          max={max}
          step={step}
          value={value}
          disabled={disabled}
          onValueChange={(v) => v !== null && onChange(v)}
          onValueCommitted={(v) => v === null && onChange(min)}
          className="w-20 text-right tabular-nums desktop:w-16"
        />
      </div>
      {description && <p className="text-[11px] text-muted-foreground">{description}</p>}
    </section>
  )
}

function LoraList({
  id,
  loras,
  files,
  onChange,
}: {
  id: string
  loras: LoraRef[]
  files: string[]
  onChange: (next: LoraRef[]) => void
}) {
  const { t } = useTranslation()
  const activeLoraFiles = new Set(loras.map((l) => l.file))
  const fileSet = new Set(files)
  const addable = files.filter((f) => !activeLoraFiles.has(f))
  const addItems = [
    { value: '', label: files.length ? t('addLora') : t('noLoraFiles') },
    ...addable.map((file) => ({ value: file, label: file })),
  ]
  const update = (i: number, weight: number) =>
    onChange(loras.map((l, j) => (j === i ? { ...l, weight } : l)))

  return (
    <div className="grid min-w-0 grid-cols-1 gap-1.5">
      <Label htmlFor={`${id}-lora-add`} className="block text-xs text-muted-foreground">
        LoRA<span className="opacity-70">{t('optional')}</span>
      </Label>
      {loras.map((lora, i) => {
        const hasFile = fileSet.has(lora.file)
        return (
          <div key={lora.file} className="grid grid-cols-1 gap-0.5">
            <div className="flex min-w-0 items-center gap-1">
              <span
                className={cn('min-w-0 flex-1 truncate text-xs', !hasFile && 'text-destructive')}
                title={hasFile ? lora.file : t('missing', { file: lora.file })}
              >
                {lora.file.replace(/\.safetensors$/i, '')}
              </span>
            <Button
              type="button"
              variant="ghost"
              size="icon-xs"
              title={t('removeFile', { file: lora.file })}
              aria-label={t('removeFile', { file: lora.file })}
              className="size-9 text-muted-foreground"
              onClick={() => onChange(loras.filter((_, j) => j !== i))}
            >
              <X className="size-3" />
            </Button>
          </div>
          <div className="flex items-center gap-2">
            <Slider
              aria-label={t('fileStrength', { file: lora.file })}
              min={-1}
              max={2}
              step={0.05}
              value={[Math.min(2, Math.max(-1, lora.weight ?? 1))]}
              onValueChange={(v) => update(i, first(v))}
              className="mr-1 flex-1"
            />
            <NumberField
              aria-label={t('fileStrength', { file: lora.file })}
              min={-4}
              max={4}
              step={0.05}
              value={lora.weight ?? 1}
              onValueChange={(v) => v !== null && update(i, v)}
              onValueCommitted={(v) => v === null && update(i, 0)}
              className="w-20 text-right tabular-nums desktop:w-16"
            />
          </div>
          </div>
        )
      })}
      <Select
        value=""
        items={addItems}
        disabled={!addable.length}
        onValueChange={(v) => v && onChange([...loras, { file: v, weight: 1 }])}
      >
        <SelectTrigger id={`${id}-lora-add`} className="font-mono">
          <SelectValue />
        </SelectTrigger>
        <SelectContent className="font-mono">
          {addItems.map((item) => (
            <SelectItem key={item.value} value={item.value} title={item.label}>
              {item.label}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </div>
  )
}

function AdvancedOptions({
  changed,
  forceOpen,
  children,
}: {
  changed: number
  forceOpen: boolean
  children: ReactNode
}) {
  const { t } = useTranslation()
  const [open, setOpen] = useState(false)
  if (forceOpen && !open) setOpen(true)
  return (
    <Collapsible
      open={open}
      onOpenChange={setOpen}
      className="rounded-lg border border-dashed px-3 py-2 data-open:pb-1"
    >
      <CollapsibleTrigger className="group/advanced flex w-full cursor-pointer items-center justify-between gap-2 rounded text-xs text-muted-foreground outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring">
        {t('advancedOptions')}
        <span className="flex items-center gap-1.5 text-[11px]">
          {changed > 0 && !open && t('nChanged', { n: changed })}
          <ChevronDown className="size-3.5 transition-transform group-data-panel-open/advanced:rotate-180" />
        </span>
      </CollapsibleTrigger>
      {/* -mx-2/px-2/pb-2 leave room for the highlight ring the overflow clip would cut off */}
      <CollapsibleContent className="-mx-2 h-(--collapsible-panel-height) overflow-hidden px-2 transition-[height] duration-200 data-ending-style:h-0 data-starting-style:h-0">
        <div className="grid gap-5 pt-3 pb-2">{children}</div>
      </CollapsibleContent>
    </Collapsible>
  )
}

function LayerListInput({
  id,
  label,
  value,
  maxLayers,
  disabled = false,
  onChange,
}: {
  id: string
  label: string
  value: number[]
  maxLayers: number
  disabled?: boolean
  onChange: (v: number[]) => void
}) {
  const { t } = useTranslation()
  return (
    <div className="grid gap-1">
      <Label htmlFor={id} className="text-[11px] text-muted-foreground">
        {label}
      </Label>
      <Input
        // remount on value change so the uncontrolled field resyncs
        key={value.join(',')}
        id={id}
        inputMode="numeric"
        placeholder={t('none')}
        defaultValue={value.join(', ')}
        disabled={disabled}
        onBlur={(e) => {
          const next = parseLayers(e.target.value, maxLayers)
          e.target.value = next.join(', ')
          onChange(next)
        }}
        onKeyDown={(e) => {
          if (e.key === 'Enter') e.currentTarget.blur()
        }}
        className="font-mono tabular-nums"
      />
    </div>
  )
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
  onComponentChange,
  highlightedField,
}: GenerationSettingsTabProps) {
  const { t } = useTranslation()
  const id = useId()
  const predictionOptions = [
    { value: 'auto', label: t('predictionAuto') },
    { value: 'epsilon', label: 'Epsilon' },
    { value: 'v_prediction', label: 'V-Prediction' },
  ]
  const hl = (field: string) =>
    highlightedField === field || highlightedField === 'all'
      ? 'ring-2 ring-primary/70 rounded-lg p-1.5 -m-1.5 transition-shadow'
      : 'transition-shadow'

  const activeArch = catalog?.architectures.find((a) => a.id === params.architecture)
  const dimMultiple = activeArch?.dimension_multiple ?? 8
  const dimBounds = lockedRatio !== null ? lockedDimensionBounds(lockedRatio, dimMultiple) : null
  const activePreset =
    SIZE_PRESETS.find((p) => matchesPreset(p, params.width, params.height, dimMultiple)) ?? null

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
  const archItems = catalog?.architectures.length
    ? catalog.architectures.map((arch) => ({ value: arch.id, label: arch.label }))
    : [{ value: params.architecture, label: params.architecture }]
  const activeSampler = params.sampler ?? activeArch?.default_sampler ?? activeArch?.samplers?.[0]
  const defaults: SamplingOptions = activeArch?.defaults ?? {}
  const option = <K extends keyof SamplingOptions>(k: K) =>
    defaults[k] == null ? null : (params[k] ?? defaults[k])
  const shift = option('shift')
  const clipSkip = option('clip_skip')
  const prediction = option('prediction')
  const schedules = availableSchedules(activeArch, activeSampler, prediction)
  const cfgRescale = option('cfg_rescale')
  const skipLayers = option('skip_layers')
  const slgLayers = option('slg_layers') ?? []
  const slgScale = option('slg_scale') ?? 0
  const skipStart = option('skip_layer_start') ?? 0
  const skipStop = option('skip_layer_stop') ?? 1
  const samplerItems = availableSamplers(activeArch, prediction)
  const maxLayers = activeArch?.dit_layers ?? Infinity
  const optionsHighlighted = highlightedField === 'options' || highlightedField === 'all'
  const hasAny = (keys: readonly (keyof SamplingOptions)[]) => keys.some((k) => defaults[k] != null)
  const countChanged = (keys: readonly (keyof SamplingOptions)[]) =>
    keys.filter(
      (k) =>
        params[k] != null &&
        defaults[k] != null &&
        JSON.stringify(params[k]) !== JSON.stringify(defaults[k]),
    ).length

  return (
    <>
      <GroupHeading>{t('model')}</GroupHeading>
      <section className={cn('grid gap-3', hl('model'))}>
        <div className="grid gap-0.5">
          <div className="flex items-center justify-between gap-2">
            <Label htmlFor={`${id}-arch`} className="text-xs text-muted-foreground">
              {t('modelArchitecture')}
            </Label>
            <Button
              type="button"
              variant="ghost"
              size="icon-xs"
              onClick={onRefreshModels}
              disabled={isRefreshingModels}
              title={t('refreshModels')}
              aria-label={t('refreshModels')}
              className="size-9 text-muted-foreground"
            >
              <RefreshCw className={cn('size-3', isRefreshingModels && 'animate-spin')} />
            </Button>
          </div>

          <Select
            value={params.architecture}
            items={archItems}
            onValueChange={(v) => {
              if (!v) return
              const found = catalog?.architectures.find((a) => a.id === v)
              if (found) onArchitectureChange(found)
            }}
          >
            <SelectTrigger id={`${id}-arch`}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {archItems.map((item) => (
                <SelectItem key={item.value} value={item.value}>
                  {item.label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>

        {activeArch?.slots.map((slot) => {
          const folderFiles = catalog?.files[slot.folder] ?? []
          const downloadable = (slot.default_files ?? []).filter((f) => !folderFiles.includes(f))
          const selected = params.components?.[slot.key] ?? ''
          const isMissingCustom =
            Boolean(selected) && !folderFiles.includes(selected) && !downloadable.includes(selected)
          const headItems = [
            { value: '', label: slot.required ? t('selectSafetensors') : t('builtInNone') },
            ...(isMissingCustom ? [{ value: selected, label: t('missing', { file: selected }) }] : []),
          ]
          const groups = [
            { label: t('local'), files: folderFiles },
            { label: t('autoDownload'), files: downloadable },
          ].filter((g) => g.files.length)
          const slotItems = [
            ...headItems,
            ...groups.flatMap((g) => g.files.map((file) => ({ value: file, label: file }))),
          ]

          return (
            <div key={slot.key} className="grid gap-1.5">
              <Label
                htmlFor={`${id}-comp-${slot.key}`}
                className="block text-xs text-muted-foreground"
              >
                {slot.label}
                {!slot.required && <span className="opacity-70">{t('optional')}</span>}
              </Label>
              <Select
                value={selected}
                items={slotItems}
                onValueChange={(v) => onComponentChange(slot.key, v ?? '')}
              >
                <SelectTrigger id={`${id}-comp-${slot.key}`} className="font-mono">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent className="font-mono">
                  {headItems.map((item) => (
                    <SelectItem key={item.value} value={item.value} title={item.label}>
                      {item.label}
                    </SelectItem>
                  ))}
                  {groups.map((g) => (
                    <SelectGroup key={g.label}>
                      <SelectGroupLabel>{g.label}</SelectGroupLabel>
                      {g.files.map((file) => (
                        <SelectItem key={file} value={file} title={file}>
                          {file}
                        </SelectItem>
                      ))}
                    </SelectGroup>
                  ))}
                </SelectContent>
              </Select>
            </div>
          )
        })}

        {activeArch && (
          <LoraList
            id={id}
            loras={params.loras ?? []}
            files={catalog?.files[activeArch.lora_folder] ?? []}
            onChange={(next) => onChange('loras', next)}
          />
        )}
      </section>

      {hasAny(MODEL_ADVANCED_KEYS) && (
        <AdvancedOptions
          changed={countChanged(MODEL_ADVANCED_KEYS)}
          forceOpen={optionsHighlighted}
        >
          {clipSkip != null && (
            <NumberSetting
              id={`${id}-clip-skip`}
              label={t('clipSkip')}
              value={clipSkip}
              min={1}
              max={12}
              step={1}
              sliderMax={4}
              description={t('clipSkipDesc')}
              className={hl('options')}
              onChange={(v) => onChange('clip_skip', v)}
            />
          )}

          {prediction != null && (
            <section className={cn('grid gap-1.5', hl('options'))}>
              <Label htmlFor={`${id}-prediction`} className="text-xs text-muted-foreground">
                {t('predictionType')}
              </Label>
              <Select
                value={prediction}
                items={predictionOptions}
                onValueChange={(v) => {
                  if (v) onChange('prediction', v as SamplingOptions['prediction'])
                }}
              >
                <SelectTrigger id={`${id}-prediction`}>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {predictionOptions.map((o) => (
                    <SelectItem key={o.value} value={o.value}>
                      {o.label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              <p className="text-[11px] text-muted-foreground">
                {t('predictionDesc')}
                {t('vPredUnsupported', {
                  list: [
                    ...(activeArch?.v_pred_unsupported_samplers ?? []),
                    ...(activeArch?.v_pred_unsupported_schedules ?? []),
                  ].join(' / '),
                })}
              </p>
            </section>
          )}
        </AdvancedOptions>
      )}

      <GroupHeading>{t('image')}</GroupHeading>
      <section className={cn('grid gap-2.5', hl('size'))}>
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
                  const ratio =
                    params.width > 0 && params.height > 0 ? params.width / params.height : 1
                  onLockedRatioChange(pressed ? ratio : null)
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
                if (lockedRatio !== null) onLockedRatioChange(preset.w / preset.h)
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
              min={dimBounds?.minWidth ?? 256}
              max={dimBounds?.maxWidth ?? 2048}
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
              min={dimBounds?.minHeight ?? 256}
              max={dimBounds?.maxHeight ?? 2048}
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

      <GroupHeading>{t('sampling')}</GroupHeading>
      {samplerItems.length > 0 && (
        <section className={cn('grid gap-1.5', hl('sampler'))}>
          <Label htmlFor={`${id}-sampler`} className="text-xs text-muted-foreground">
            {t('sampler')}
          </Label>
          <Select
            value={params.sampler ?? samplerItems[0]}
            items={samplerItems.map((s) => ({ value: s, label: s }))}
            onValueChange={(v) => {
              if (v) onChange('sampler', v)
            }}
          >
            <SelectTrigger id={`${id}-sampler`}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {samplerItems.map((s) => (
                <SelectItem key={s} value={s}>
                  {s}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </section>
      )}

      {schedules.length > 1 && (
        <section className={cn('grid gap-1.5', hl('sampler'))}>
          <Label htmlFor={`${id}-scheduler`} className="text-xs text-muted-foreground">
            {t('scheduleType')}
          </Label>
          <Select
            value={params.scheduler ?? schedules[0]}
            items={schedules.map((s) => ({ value: s, label: s }))}
            onValueChange={(v) => {
              if (v) onChange('scheduler', v)
            }}
          >
            <SelectTrigger id={`${id}-scheduler`}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {schedules.map((s) => (
                <SelectItem key={s} value={s}>
                  {s}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </section>
      )}

      <NumberSetting
        id={`${id}-steps`}
        label={t('steps')}
        value={params.steps}
        min={1}
        max={150}
        step={1}
        sliderMax={80}
        className={hl('steps')}
        onChange={(v) => onChange('steps', v)}
      />

      <NumberSetting
        id={`${id}-cfg`}
        label={t('cfgScale')}
        value={params.cfg}
        min={0}
        max={30}
        step={0.5}
        sliderMax={20}
        className={hl('cfg')}
        onChange={(v) => onChange('cfg', v)}
      />

      <section className={cn('grid gap-0.5', hl('seed'))}>
        <div className="flex items-center justify-between gap-2">
          <Label htmlFor={`${id}-seed`} className="text-xs text-muted-foreground">
            {t('seed')}
          </Label>
          <Button
            type="button"
            variant="ghost"
            size="xs"
            onClick={() => onChange('seed', null)}
            className="h-9 gap-1 px-2.5 text-muted-foreground hover:text-foreground"
          >
            <Dices className="size-3" />
            {t('random')}
          </Button>
        </div>
        <Input
          id={`${id}-seed`}
          inputMode="numeric"
          placeholder={t('random')}
          value={params.seed ?? ''}
          onChange={(e) => {
            const digits = e.target.value.replace(/\D/g, '')
            onChange('seed', digits ? clampSeed(digits) : null)
          }}
          onKeyDown={(e) => {
            if (e.key === 'Enter') e.currentTarget.blur()
          }}
          className="font-mono tabular-nums"
        />
      </section>

      {hasAny(SAMPLING_ADVANCED_KEYS) && (
        <AdvancedOptions
          changed={countChanged(SAMPLING_ADVANCED_KEYS)}
          forceOpen={optionsHighlighted}
        >
          {cfgRescale != null && (
            <NumberSetting
              id={`${id}-cfg-rescale`}
              label={t('cfgRescale')}
              value={cfgRescale}
              min={0}
              max={1}
              step={0.05}
              disabled={params.cfg <= 1}
              description={params.cfg <= 1 ? t('cfgRescaleNoEffect') : t('cfgRescaleDesc')}
              className={hl('options')}
              onChange={(v) => onChange('cfg_rescale', v)}
            />
          )}

          {shift != null && (
            <NumberSetting
              id={`${id}-shift`}
              label={t('shift')}
              value={shift}
              min={0.1}
              max={20}
              step={0.1}
              sliderMax={10}
              description={t('shiftDesc')}
              className={hl('options')}
              onChange={(v) => onChange('shift', v)}
            />
          )}

          {skipLayers != null && (
            <section className={cn('grid gap-2', hl('options'))}>
              <span className="text-xs text-muted-foreground">{t('skipLayers')}</span>
              <LayerListInput
                id={`${id}-skip-layers`}
                label={params.cfg === 1 ? t('negBranchOff') : t('negBranch')}
                value={skipLayers}
                maxLayers={maxLayers}
                disabled={params.cfg === 1}
                onChange={(v) => onChange('skip_layers', v)}
              />
              <LayerListInput
                id={`${id}-slg-layers`}
                label={t('slgExtraPass')}
                value={slgLayers}
                maxLayers={maxLayers}
                onChange={(v) => onChange('slg_layers', v)}
              />
              <div className="grid grid-cols-3 gap-1.5">
                {(
                  [
                    ['slg_scale', t('slgScale'), slgScale, 10],
                    ['skip_layer_start', t('start'), skipStart, skipStop],
                    ['skip_layer_stop', t('end'), skipStop, 1],
                  ] as const
                ).map(([key, label, value, max]) => (
                  <div key={key} className="grid gap-1">
                    <Label
                      htmlFor={`${id}-${key}`}
                      className="text-[11px] text-muted-foreground"
                    >
                      {label}
                    </Label>
                    <NumberField
                      id={`${id}-${key}`}
                      min={key === 'skip_layer_stop' ? skipStart : 0}
                      max={max}
                      step={key === 'slg_scale' ? 0.5 : 0.05}
                      value={value}
                      disabled={key === 'slg_scale' && slgLayers.length === 0}
                      onValueChange={(v) => v !== null && onChange(key, v)}
                      onValueCommitted={(v) =>
                        v === null && onChange(key, key === 'skip_layer_stop' ? skipStart : 0)
                      }
                      className="tabular-nums"
                    />
                  </div>
                ))}
              </div>
              <p className="text-[11px] text-muted-foreground">
                {t('skipLayersHelp', {
                  range: Number.isFinite(maxLayers) ? t('paren', { text: `0–${maxLayers - 1}` }) : '',
                })}
              </p>
            </section>
          )}
        </AdvancedOptions>
      )}
    </>
  )
}
