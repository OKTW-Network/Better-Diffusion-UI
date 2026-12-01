import { Fragment, useId, useState, type ComponentProps, type ReactNode } from 'react'
import { useMutation } from '@tanstack/react-query'
import {
  ArrowLeftRight,
  ChevronDown,
  Dices,
  Moon,
  Power,
  RefreshCw,
  Settings,
  SlidersHorizontal,
  Sun,
  Trash2,
  X,
} from 'lucide-react'
import {
  collectGarbage,
  shutdownServer,
  type ArchitectureInfo,
  type CpuOffloadMode,
  type DeviceInfo,
  type GenerateParams,
  type ModelsCatalog,
  type SamplingOptions,
  type SystemSettings,
} from '@/api/client'
import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { Slider } from '@/components/ui/slider'
import { Switch } from '@/components/ui/switch'
import { availableSamplers, clampDimension, cn } from '@/lib/utils'
import type { SettingsTab } from '@/types'

interface SettingsSidebarProps {
  params: GenerateParams
  onChange: <K extends keyof GenerateParams>(k: K, v: GenerateParams[K]) => void
  onSizeChange: (w: number, h: number) => void
  catalog: ModelsCatalog | undefined
  onRefreshModels: () => void
  isRefreshingModels: boolean
  onRefreshSystem: () => void
  isRefreshingSystem: boolean
  onArchitectureChange: (arch: ArchitectureInfo) => void
  onComponentChange: (slotKey: string, value: string) => void
  deviceInfo: DeviceInfo | undefined
  healthError: boolean
  systemSettings: SystemSettings
  onSystemSettingsChange: (next: SystemSettings) => void
  settingsDisabled?: boolean
  settingsError?: string | null
  highlightedField: string | null
  darkMode: boolean
  onToggleDarkMode: () => void
  activeTab: SettingsTab
  onTabChange: (tab: SettingsTab) => void
  onClose?: () => void
  compact?: boolean
  className?: string
}

const SIZE_PRESETS: Array<{ label: string; w: number; h: number }> = [
  { label: '1:1', w: 1024, h: 1024 },
  { label: '2:3', w: 832, h: 1216 },
  { label: '3:2', w: 1216, h: 832 },
  { label: '3:4', w: 896, h: 1152 },
  { label: '9:16', w: 768, h: 1344 },
  { label: '16:9', w: 1344, h: 768 },
]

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

const CPU_OFFLOAD_OPTIONS: Array<{
  value: CpuOffloadMode
  label: string
  description: string
}> = [
  {
    value: 'off',
    label: 'Off (Full GPU)',
    description: 'Keep entire model in VRAM (fastest)',
  },
  {
    value: 'model',
    label: 'Model CPU Offload',
    description: 'Move one component to GPU at a time',
  },
  {
    value: 'group',
    label: 'Group CPU Offload',
    description: 'Offload layers with async prefetch (low VRAM, faster than sequential)',
  },
  {
    value: 'sequential',
    label: 'Sequential CPU Offload',
    description: 'Offload individual layers (lowest VRAM, slowest)',
  },
]

const first = (v: number | readonly number[]) => (typeof v === 'number' ? v : v[0])

const stepDecimals = (step: number) => String(step).split('.')[1]?.length ?? 0

function NumberInput({
  value,
  step,
  onChange,
  onBlur,
  ...props
}: Omit<ComponentProps<typeof Input>, 'value' | 'step' | 'onChange' | 'type'> & {
  value: number
  step: number
  onChange: (v: number) => void
}) {
  const [draft, setDraft] = useState<string | null>(null)
  return (
    <Input
      {...props}
      type="number"
      inputMode="decimal"
      step={step}
      value={draft ?? value.toFixed(Math.max(stepDecimals(step), stepDecimals(value)))}
      onChange={(e) => {
        setDraft(e.target.value)
        const v = e.target.valueAsNumber
        if (Number.isFinite(v)) onChange(v)
      }}
      onBlur={(e) => {
        setDraft(null)
        onBlur?.(e)
      }}
    />
  )
}

const PREDICTION_OPTIONS = [
  { value: 'auto', label: 'Auto (from checkpoint)' },
  { value: 'epsilon', label: 'Epsilon' },
  { value: 'v_prediction', label: 'V-Prediction' },
]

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
  const clamp = (v: number) => {
    const n = Math.min(max, Math.max(min, Number.isFinite(v) ? v : min))
    return Number.isInteger(step) ? Math.round(n) : n
  }
  return (
    <section className={cn('grid gap-2.5', className)}>
      <div className="flex items-center justify-between gap-2">
        <Label htmlFor={id} className="text-xs text-muted-foreground">
          {label}
        </Label>
        <NumberInput
          id={id}
          min={min}
          max={max}
          step={step}
          value={value}
          disabled={disabled}
          onChange={onChange}
          onBlur={(e) => onChange(clamp(e.target.valueAsNumber))}
          className="w-20 text-right tabular-nums desktop:h-7! desktop:w-16"
        />
      </div>
      <Slider
        min={min}
        max={sliderMax}
        step={step}
        disabled={disabled}
        value={[Math.min(sliderMax, Math.max(min, value))]}
        onValueChange={(v) => onChange(first(v))}
      />
      {description && <p className="text-[11px] text-muted-foreground">{description}</p>}
    </section>
  )
}

function GroupHeading({ children }: { children: ReactNode }) {
  return (
    <h2 className="-mb-2 border-t pt-4 text-[11px] font-semibold tracking-wider text-muted-foreground/80 uppercase first:border-t-0 first:pt-0">
      {children}
    </h2>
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
  const [open, setOpen] = useState(false)
  if (forceOpen && !open) setOpen(true)
  return (
    <details
      open={open}
      onToggle={(e) => setOpen(e.currentTarget.open)}
      className="group/advanced rounded-lg border border-dashed px-3 py-2 open:pb-3"
    >
      <summary className="flex cursor-pointer list-none items-center justify-between gap-2 text-xs text-muted-foreground hover:text-foreground [&::-webkit-details-marker]:hidden">
        Advanced options
        <span className="flex items-center gap-1.5 text-[11px]">
          {changed > 0 && !open && `${changed} changed`}
          <ChevronDown className="size-3.5 transition-transform group-open/advanced:rotate-180" />
        </span>
      </summary>
      <div className="mt-3 grid gap-5">{children}</div>
    </details>
  )
}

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

const parseLayers =(text: string, max: number) => [
  ...new Set(
    text
      .split(/[\s,]+/)
      .filter(Boolean)
      .map(Number)
      .filter((n) => Number.isInteger(n) && n >= 0 && n < max),
  ),
]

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
        placeholder="None"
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

export function SettingsSidebar({
  params,
  onChange,
  onSizeChange,
  catalog,
  onRefreshModels,
  isRefreshingModels,
  onRefreshSystem,
  isRefreshingSystem,
  onArchitectureChange,
  onComponentChange,
  deviceInfo,
  healthError,
  systemSettings,
  onSystemSettingsChange,
  settingsDisabled = false,
  settingsError = null,
  highlightedField,
  darkMode,
  onToggleDarkMode,
  activeTab,
  onTabChange,
  onClose,
  compact = false,
  className,
}: SettingsSidebarProps) {
  const id = useId()
  const [confirmShutdown, setConfirmShutdown] = useState(false)
  const gcMutation = useMutation({ mutationFn: collectGarbage })
  const shutdownMutation = useMutation({
    mutationFn: shutdownServer,
    onSettled: () => setConfirmShutdown(false),
  })
  const hl =(field: string) =>
    highlightedField === field || highlightedField === 'all'
      ? 'ring-2 ring-primary/70 rounded-lg p-1.5 -m-1.5 transition-all'
      : 'transition-all'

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

  let statusDotClass = 'bg-amber-500'
  if (gpuName) {
    statusDotClass = 'bg-emerald-500'
  } else if (healthError) {
    statusDotClass = 'bg-destructive'
  }

  const activeArch = catalog?.architectures.find((a) => a.id === params.architecture)
  const dimMultiple = activeArch?.dimension_multiple ?? 8
  const archItems = catalog?.architectures.length
    ? catalog.architectures.map((arch) => ({ value: arch.id, label: arch.label }))
    : [{ value: params.architecture, label: params.architecture }]
  const activeOffload =
    CPU_OFFLOAD_OPTIONS.find((opt) => opt.value === systemSettings.cpu_offload) ??
    CPU_OFFLOAD_OPTIONS[0]
  const activeSampler = params.sampler ?? activeArch?.default_sampler ?? activeArch?.samplers?.[0]
  const schedules = (activeSampler && activeArch?.schedulers?.[activeSampler]) || []
  const defaults: SamplingOptions = activeArch?.defaults ?? {}
  const option = <K extends keyof SamplingOptions>(k: K) =>
    defaults[k] == null ? null : (params[k] ?? defaults[k])
  const shift = option('shift')
  const clipSkip = option('clip_skip')
  const prediction = option('prediction')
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
    <aside
      aria-label="Settings"
      className={cn(
        'flex h-full min-h-0 shrink-0 flex-col border-l bg-card/50',
        compact ? 'w-64 xl:w-72' : 'w-72 xl:w-80',
        className,
      )}
    >
      <header className="flex shrink-0 items-center justify-between gap-2 border-b px-4 py-3">
        <div className="min-w-0">
          <h1 className="truncate text-sm font-semibold">Better Diffusion UI</h1>
          <div className="mt-0.5 flex items-center gap-1.5 text-[11px] text-muted-foreground">
            <span className={cn('size-1.5 shrink-0 rounded-full', statusDotClass)} />
            <span className="truncate">
              {gpuName ?? (healthError ? 'Backend offline' : 'Connecting…')}
            </span>
          </div>
        </div>

        <div className="flex shrink-0 items-center gap-1">
          <Button
            type="button"
            variant="ghost"
            size="icon-sm"
            onClick={onToggleDarkMode}
            title={darkMode ? 'Switch to light mode' : 'Switch to dark mode'}
            aria-label="Toggle theme"
            className="size-9 desktop:size-7"
          >
            {darkMode ? <Sun /> : <Moon />}
          </Button>
          {onClose && (
            <Button
              type="button"
              variant="ghost"
              size="icon-sm"
              onClick={onClose}
              title="Close settings"
              aria-label="Close settings"
              className="size-9 desktop:size-7"
            >
              <X />
            </Button>
          )}
        </div>
      </header>

      <div className="shrink-0 border-b px-3 py-2">
        <div
          role="tablist"
          aria-label="Settings sections"
          className="grid grid-cols-2 gap-1 rounded-lg bg-muted p-1"
        >
          <button
            id={`${id}-tab-generation`}
            type="button"
            role="tab"
            aria-selected={activeTab === 'generation'}
            aria-controls={`${id}-panel-generation`}
            onClick={() => onTabChange('generation')}
            className={cn(
              'flex items-center justify-center gap-1.5 rounded-md px-2 py-2 text-xs font-medium transition-all desktop:py-1',
              activeTab === 'generation'
                ? 'bg-background text-foreground shadow-xs'
                : 'text-muted-foreground hover:text-foreground',
            )}
          >
            <SlidersHorizontal className="size-3.5" />
            Generation
          </button>
          <button
            id={`${id}-tab-system`}
            type="button"
            role="tab"
            aria-selected={activeTab === 'system'}
            aria-controls={`${id}-panel-system`}
            onClick={() => onTabChange('system')}
            className={cn(
              'flex items-center justify-center gap-1.5 rounded-md px-2 py-2 text-xs font-medium transition-all desktop:py-1',
              activeTab === 'system'
                ? 'bg-background text-foreground shadow-xs'
                : 'text-muted-foreground hover:text-foreground',
            )}
          >
            <Settings className="size-3.5" />
            System
          </button>
        </div>
      </div>

      <div
        id={`${id}-panel-${activeTab}`}
        role="tabpanel"
        aria-labelledby={`${id}-tab-${activeTab}`}
        className="thin-scrollbar flex min-h-0 flex-1 flex-col gap-5 overflow-y-auto px-5 py-4 desktop:p-4"
      >
        {activeTab === 'generation' ? (
          <Fragment key="generation">
        <GroupHeading>Model</GroupHeading>
        <section className={cn('grid gap-3', hl('model'))}>
          <div className="flex items-center justify-between gap-2">
            <Label htmlFor={`${id}-arch`} className="text-xs text-muted-foreground">
              Model Architecture
            </Label>
            <Button
              type="button"
              variant="ghost"
              size="icon-xs"
              onClick={onRefreshModels}
              disabled={isRefreshingModels}
              title="Refresh model folders"
              aria-label="Refresh model folders"
              className="size-8 desktop:size-6"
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

          {activeArch?.slots.map((slot) => {
            const folderFiles = catalog?.files[slot.folder] ?? []
            const defaultFiles = slot.default_files ?? []
            const options = [
              ...folderFiles,
              ...defaultFiles.filter((f) => !folderFiles.includes(f)),
            ]
            const selected = params.components?.[slot.key] ?? ''
            const isMissingCustom = Boolean(selected) && !options.includes(selected)
            const slotItems = [
              { value: '', label: slot.required ? 'Select .safetensors…' : 'Built-in / None' },
              ...(isMissingCustom ? [{ value: selected, label: `${selected} (missing)` }] : []),
              ...options.map((file) => ({ value: file, label: file })),
            ]

            return (
              <div key={slot.key} className="grid gap-1">
                <Label
                  htmlFor={`${id}-comp-${slot.key}`}
                  className="text-[11px] text-muted-foreground"
                >
                  {slot.label}
                  {!slot.required && <span className="ml-1 opacity-70">(Optional)</span>}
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
                    {slotItems.map((item) => (
                      <SelectItem key={item.value} value={item.value} title={item.label}>
                        {item.label}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            )
          })}
        </section>

        {hasAny(MODEL_ADVANCED_KEYS) && (
          <AdvancedOptions
            changed={countChanged(MODEL_ADVANCED_KEYS)}
            forceOpen={optionsHighlighted}
          >
            {clipSkip != null && (
              <NumberSetting
                id={`${id}-clip-skip`}
                label="Clip Skip"
                value={clipSkip}
                min={1}
                max={12}
                step={1}
                sliderMax={4}
                description="CLIP layer used for the prompt, counted from the end. SDXL default is 2"
                className={hl('options')}
                onChange={(v) => onChange('clip_skip', v)}
              />
            )}

            {prediction != null && (
              <section className={cn('grid gap-1.5', hl('options'))}>
                <Label htmlFor={`${id}-prediction`} className="text-xs text-muted-foreground">
                  Prediction Type
                </Label>
                <Select
                  value={prediction}
                  items={PREDICTION_OPTIONS}
                  onValueChange={(v) => {
                    if (v) onChange('prediction', v as SamplingOptions['prediction'])
                  }}
                >
                  <SelectTrigger id={`${id}-prediction`}>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {PREDICTION_OPTIONS.map((o) => (
                      <SelectItem key={o.value} value={o.value}>
                        {o.label}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
                <p className="text-[11px] text-muted-foreground">
                  V-prediction uses zero terminal SNR; pick it for v-pred models without the
                  checkpoint marker. {activeArch?.v_pred_unsupported_samplers?.join(' / ')} can't
                  run v-prediction models
                </p>
              </section>
            )}
          </AdvancedOptions>
        )}

        <GroupHeading>Image</GroupHeading>
        <section className={cn('grid gap-2.5', hl('size'))}>
          <div className="flex items-center justify-between gap-2">
            <Label className="text-xs text-muted-foreground">Dimensions (W × H)</Label>
            <span className="text-[11px] text-muted-foreground tabular-nums">
              {params.width} × {params.height}
            </span>
          </div>

          <div className="grid grid-cols-3 gap-1.5">
            {SIZE_PRESETS.map((preset) => {
              const active = params.width === preset.w && params.height === preset.h
              return (
                <Button
                  key={preset.label}
                  type="button"
                  variant={active ? 'secondary' : 'outline'}
                  size="xs"
                  aria-pressed={active}
                  title={`${preset.w} × ${preset.h}`}
                  onClick={() => onSizeChange(preset.w, preset.h)}
                  className={cn(
                    'h-auto flex-col gap-1 py-1.5 text-[11px] leading-none tabular-nums',
                    active && 'border-primary/50 font-semibold',
                  )}
                >
                  <AspectRatioIcon
                    width={preset.w}
                    height={preset.h}
                    active={active}
                    className={cn(
                      'transition-colors',
                      active
                        ? 'text-foreground'
                        : 'text-muted-foreground group-hover/button:text-foreground',
                    )}
                  />
                  <span>{preset.label}</span>
                </Button>
              )
            })}
          </div>

          <div className="flex items-end gap-1.5">
            <div className="grid flex-1 gap-1">
              <Label htmlFor={`${id}-width`} className="text-[11px] text-muted-foreground">
                Width
              </Label>
              <Input
                id={`${id}-width`}
                type="number"
                inputMode="numeric"
                min={256}
                max={2048}
                step={dimMultiple}
                value={params.width}
                onChange={(e) => {
                  const v = e.target.valueAsNumber
                  if (Number.isFinite(v)) onChange('width', v)
                }}
                onBlur={(e) => onChange('width', clampDimension(e.target.valueAsNumber, dimMultiple))}
                className="tabular-nums"
              />
            </div>

            <Button
              type="button"
              variant="ghost"
              size="icon-sm"
              onClick={() => onSizeChange(params.height, params.width)}
              title="Swap width and height"
              aria-label="Swap width and height"
              className="mb-0.5 size-9 shrink-0 desktop:size-7"
            >
              <ArrowLeftRight />
            </Button>

            <div className="grid flex-1 gap-1">
              <Label htmlFor={`${id}-height`} className="text-[11px] text-muted-foreground">
                Height
              </Label>
              <Input
                id={`${id}-height`}
                type="number"
                inputMode="numeric"
                min={256}
                max={2048}
                step={dimMultiple}
                value={params.height}
                onChange={(e) => {
                  const v = e.target.valueAsNumber
                  if (Number.isFinite(v)) onChange('height', v)
                }}
                onBlur={(e) => onChange('height', clampDimension(e.target.valueAsNumber, dimMultiple))}
                className="tabular-nums"
              />
            </div>
          </div>
        </section>

        <GroupHeading>Sampling</GroupHeading>
        {samplerItems.length > 0 && (
          <section className={cn('grid gap-1.5', hl('sampler'))}>
            <Label htmlFor={`${id}-sampler`} className="text-xs text-muted-foreground">
              Sampler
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
              Schedule Type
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

        <section className={cn('grid gap-2.5', hl('steps'))}>
          <div className="flex items-center justify-between gap-2">
            <Label htmlFor={`${id}-steps`} className="text-xs text-muted-foreground">
              Steps
            </Label>
            <Input
              id={`${id}-steps`}
              type="number"
              inputMode="numeric"
              min={1}
              max={150}
              value={params.steps}
              onChange={(e) => {
                const v = e.target.valueAsNumber
                if (Number.isFinite(v)) onChange('steps', v)
              }}
              onBlur={(e) => {
                const v = e.target.valueAsNumber
                const next = Math.round(Math.min(150, Math.max(1, Number.isFinite(v) ? v : 1)))
                onChange('steps', next)
              }}
              className="w-20 text-right tabular-nums desktop:h-7! desktop:w-16"
            />
          </div>
          <Slider
            min={1}
            max={80}
            value={[Math.min(80, Math.max(1, params.steps))]}
            onValueChange={(v) => onChange('steps', first(v))}
          />
        </section>

        <section className={cn('grid gap-2.5', hl('cfg'))}>
          <div className="flex items-center justify-between gap-2">
            <Label htmlFor={`${id}-cfg`} className="text-xs text-muted-foreground">
              CFG Scale
            </Label>
            <NumberInput
              id={`${id}-cfg`}
              min={0}
              max={30}
              step={0.5}
              value={params.cfg}
              onChange={(v) => onChange('cfg', v)}
              onBlur={(e) => {
                const v = e.target.valueAsNumber
                const next = Math.min(30, Math.max(0, Number.isFinite(v) ? v : 0))
                onChange('cfg', next)
              }}
              className="w-20 text-right tabular-nums desktop:h-7! desktop:w-16"
            />
          </div>
          <Slider
            min={0}
            max={20}
            step={0.5}
            value={[Math.min(20, Math.max(0, params.cfg))]}
            onValueChange={(v) => onChange('cfg', first(v))}
          />
        </section>

        <section className={cn('grid gap-2', hl('seed'))}>
          <div className="flex items-center justify-between gap-2">
            <Label htmlFor={`${id}-seed`} className="text-xs text-muted-foreground">
              Seed
            </Label>
            <Button
              type="button"
              variant="ghost"
              size="xs"
              onClick={() => onChange('seed', null)}
              className="h-8 gap-1 px-2.5 text-muted-foreground hover:text-foreground desktop:h-6 desktop:px-2"
            >
              <Dices className="size-3" />
              Random
            </Button>
          </div>
          <Input
            id={`${id}-seed`}
            type="number"
            inputMode="numeric"
            min={0}
            max={4294967295}
            placeholder="Random"
            value={params.seed ?? ''}
            onChange={(e) => {
              if (e.target.value === '') {
                onChange('seed', null)
                return
              }
              const v = e.target.valueAsNumber
              if (Number.isFinite(v)) {
                onChange('seed', Math.min(4294967295, Math.max(0, Math.floor(v))))
              }
            }}
            className="font-mono text-base tabular-nums desktop:text-xs"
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
                  label="CFG Rescale"
                  value={cfgRescale}
                  min={0}
                  max={1}
                  step={0.05}
                  disabled={params.cfg <= 1}
                  description={
                    params.cfg <= 1
                      ? 'No effect when CFG Scale is 1 or lower'
                      : 'Reduces overexposure at high CFG; 0.7 is typical for v-prediction models'
                  }
                  className={hl('options')}
                  onChange={(v) => onChange('cfg_rescale', v)}
                />
              )}

              {shift != null && (
                <NumberSetting
                  id={`${id}-shift`}
                  label="Shift"
                  value={shift}
                  min={0.1}
                  max={20}
                  step={0.1}
                  sliderMax={10}
                  description="Higher values spend more steps on composition, lower on detail"
                  className={hl('options')}
                  onChange={(v) => onChange('shift', v)}
                />
              )}

              {skipLayers != null && (
                <section className={cn('grid gap-2', hl('options'))}>
                  <span className="text-xs text-muted-foreground">Skip Layers</span>
                  <LayerListInput
                    id={`${id}-skip-layers`}
                    label={
                      params.cfg === 1
                        ? 'Negative branch (off: CFG Scale is 1)'
                        : 'Negative branch (CFG)'
                    }
                    value={skipLayers}
                    maxLayers={maxLayers}
                    disabled={params.cfg === 1}
                    onChange={(v) => onChange('skip_layers', v)}
                  />
                  <LayerListInput
                    id={`${id}-slg-layers`}
                    label="Skip Layer Guidance (extra pass)"
                    value={slgLayers}
                    maxLayers={maxLayers}
                    onChange={(v) => onChange('slg_layers', v)}
                  />
                  <div className="grid grid-cols-3 gap-1.5">
                    {(
                      [
                        ['slg_scale', 'SLG Scale', slgScale, 10],
                        ['skip_layer_start', 'Start', skipStart, skipStop],
                        ['skip_layer_stop', 'End', skipStop, 1],
                      ] as const
                    ).map(([key, label, value, max]) => (
                      <div key={key} className="grid gap-1">
                        <Label
                          htmlFor={`${id}-${key}`}
                          className="text-[11px] text-muted-foreground"
                        >
                          {label}
                        </Label>
                        <NumberInput
                          id={`${id}-${key}`}
                          min={key === 'skip_layer_stop' ? skipStart : 0}
                          max={max}
                          step={key === 'slg_scale' ? 0.5 : 0.05}
                          value={value}
                          disabled={key === 'slg_scale' && slgLayers.length === 0}
                          onChange={(v) => onChange(key, v)}
                          onBlur={(e) => {
                            const v = e.target.valueAsNumber
                            const lo = key === 'skip_layer_stop' ? skipStart : 0
                            onChange(key, Math.min(max, Math.max(lo, Number.isFinite(v) ? v : lo)))
                          }}
                          className="tabular-nums"
                        />
                      </div>
                    ))}
                  </div>
                  <p className="text-[11px] text-muted-foreground">
                    Zero-based DiT block indices
                    {Number.isFinite(maxLayers) ? ` (0–${maxLayers - 1})` : ''}, comma separated.
                    SLG runs only with layers and a scale above 0. Start / End limit both to that
                    fraction of the steps
                  </p>
                </section>
              )}
          </AdvancedOptions>
        )}
          </Fragment>
        ) : (
          <Fragment key="system">
            <GroupHeading>Memory</GroupHeading>
            <section className="grid gap-1.5">
              <Label htmlFor={`${id}-cpu-offload`} className="text-xs text-muted-foreground">
                CPU Offload
              </Label>
              <Select
                value={systemSettings.cpu_offload}
                items={CPU_OFFLOAD_OPTIONS}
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
                  {CPU_OFFLOAD_OPTIONS.map((opt) => (
                    <SelectItem key={opt.value} value={opt.value}>
                      {opt.label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              <p className="text-[11px] text-muted-foreground">{activeOffload.description}</p>
            </section>

            <section className="grid gap-1.5">
              <Label htmlFor={`${id}-vae-tile-size`} className="text-xs text-muted-foreground">
                VAE Tiling (px)
              </Label>
              <div className="flex items-center gap-2">
                <Switch
                  aria-label="Enable VAE tiling"
                  checked={systemSettings.vae_tiling}
                  disabled={settingsDisabled}
                  onCheckedChange={(checked) =>
                    onSystemSettingsChange({ ...systemSettings, vae_tiling: checked })
                  }
                />
                <Input
                  // remount on server value change so the uncontrolled field resyncs
                  key={systemSettings.vae_tile_size}
                  id={`${id}-vae-tile-size`}
                  type="number"
                  inputMode="numeric"
                  min={256}
                  max={2048}
                  step={64}
                  defaultValue={systemSettings.vae_tile_size}
                  disabled={settingsDisabled || !systemSettings.vae_tiling}
                  onBlur={(e) => {
                    const next = clampDimension(e.target.valueAsNumber, 64)
                    e.target.value = String(next)
                    if (next !== systemSettings.vae_tile_size) {
                      onSystemSettingsChange({ ...systemSettings, vae_tile_size: next })
                    }
                  }}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') e.currentTarget.blur()
                  }}
                  className="tabular-nums"
                />
              </div>
              <p className="text-[11px] text-muted-foreground">
                Decode the image in tiles to cut peak VRAM
              </p>
            </section>

            <GroupHeading>Performance</GroupHeading>
            <section className="grid gap-1.5">
              <div className="flex items-center justify-between gap-2">
                <Label htmlFor={`${id}-torch-compile`} className="text-xs text-muted-foreground">
                  torch.compile
                </Label>
                <Switch
                  id={`${id}-torch-compile`}
                  checked={torchCompile}
                  disabled={settingsDisabled || noTriton}
                  onCheckedChange={(checked) =>
                    onSystemSettingsChange({ ...systemSettings, torch_compile: checked })
                  }
                />
              </div>
              <p className="text-[11px] text-muted-foreground">
                Compile the model into optimized GPU code for faster generation. The first image at
                each size is slower while it compiles
                {noTriton && '. Unavailable: Triton is not installed or does not support this GPU'}
              </p>
            </section>

            <section className="grid gap-1.5">
              <div className="flex items-center justify-between gap-2">
                <Label htmlFor={`${id}-quant-matmul`} className="text-xs text-muted-foreground">
                  INT8 / FP8 Matmul
                </Label>
                <Switch
                  id={`${id}-quant-matmul`}
                  checked={torchCompile && systemSettings.quant_matmul}
                  disabled={settingsDisabled || !torchCompile}
                  onCheckedChange={(checked) =>
                    onSystemSettingsChange({ ...systemSettings, quant_matmul: checked })
                  }
                />
              </div>
              <p className="text-[11px] text-muted-foreground">
                Run quantized models with INT8 / FP8 math instead of restoring bf16 weights. Faster,
                with slightly different images. FP8 needs RTX 40 or newer on NVIDIA, RDNA4 on AMD.
                Requires torch.compile
              </p>
            </section>

            <section className="grid gap-1.5">
              <div className="flex items-center justify-between gap-2">
                <Label htmlFor={`${id}-tunable-op`} className="text-xs text-muted-foreground">
                  TunableOp
                </Label>
                <Switch
                  id={`${id}-tunable-op`}
                  checked={systemSettings.tunable_op}
                  disabled={settingsDisabled}
                  onCheckedChange={(checked) =>
                    onSystemSettingsChange({ ...systemSettings, tunable_op: checked })
                  }
                />
              </div>
              <p className="text-[11px] text-muted-foreground">
                Benchmark GPU matrix kernels and use the fastest for faster generation. The first image
                at each size is slower while it benchmarks. NVIDIA/AMD only
              </p>
            </section>

            <GroupHeading>Reproducibility</GroupHeading>
            <section className="grid gap-1.5">
              <div className="flex items-center justify-between gap-2">
                <Label htmlFor={`${id}-cpu-rng`} className="text-xs text-muted-foreground">
                  CPU Random
                </Label>
                <Switch
                  id={`${id}-cpu-rng`}
                  checked={systemSettings.cpu_rng}
                  disabled={settingsDisabled}
                  onCheckedChange={(checked) =>
                    onSystemSettingsChange({ ...systemSettings, cpu_rng: checked })
                  }
                />
              </div>
              <p className="text-[11px] text-muted-foreground">
                Generate seed noise on the CPU so the same seed gives the same image on any GPU. Off
                uses the GPU generator
              </p>
              {settingsError && <p className="text-[11px] text-destructive">{settingsError}</p>}
            </section>

            <GroupHeading>System</GroupHeading>
            <section className="grid gap-2.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs text-muted-foreground">System Info</span>
                <Button
                  type="button"
                  variant="ghost"
                  size="icon-xs"
                  onClick={onRefreshSystem}
                  disabled={isRefreshingSystem}
                  title="Refresh system info"
                  aria-label="Refresh system info"
                  className="size-8 desktop:size-6"
                >
                  <RefreshCw className={cn('size-3', isRefreshingSystem && 'animate-spin')} />
                </Button>
              </div>
              <div className="grid gap-2 rounded-lg border border-border/70 bg-background/60 p-3 text-xs">
                <div className="flex items-center justify-between gap-3">
                  <span className="text-muted-foreground">GPU</span>
                  <span className="truncate font-medium">
                    {gpuName ?? (healthError ? 'Backend offline' : 'None')}
                  </span>
                </div>
                <div className="flex items-center justify-between gap-3">
                  <span className="text-muted-foreground">Backend</span>
                  <span className="font-mono text-[11px]">{backendLabel}</span>
                </div>
                <div className="flex items-center justify-between gap-3">
                  <span className="text-muted-foreground">PyTorch</span>
                  <span className="truncate font-mono text-[11px]">
                    {deviceInfo?.torch ?? '—'}
                  </span>
                </div>
                <div className="grid gap-1 border-t border-border/60 pt-2">
                  <span className="text-muted-foreground">Models Folder</span>
                  <span className="font-mono text-[11px] break-all text-foreground/80">
                    {catalog?.models_dir ?? '—'}
                  </span>
                </div>
              </div>
            </section>

            <section className="grid gap-1.5">
              <span className="text-xs text-muted-foreground">Server</span>
              <div className="grid grid-cols-2 gap-1.5">
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  disabled={gcMutation.isPending || shutdownMutation.isSuccess}
                  onClick={() => gcMutation.mutate()}
                  title="Run garbage collection and release cached GPU / pinned memory"
                >
                  <Trash2 />
                  {gcMutation.isPending ? 'Freeing…' : 'Free Memory'}
                </Button>
                <Button
                  type="button"
                  variant="destructive"
                  size="sm"
                  disabled={shutdownMutation.isPending || shutdownMutation.isSuccess}
                  onClick={() => setConfirmShutdown(true)}
                >
                  <Power />
                  Shut Down
                </Button>
              </div>
              {gcMutation.isSuccess && !shutdownMutation.isSuccess && (
                <p className="text-[11px] text-muted-foreground">Unused memory released</p>
              )}
              {shutdownMutation.isSuccess && (
                <p className="text-[11px] text-muted-foreground">Server stopped</p>
              )}
              {(gcMutation.error ?? shutdownMutation.error) && (
                <p className="text-[11px] text-destructive">
                  {String(gcMutation.error ?? shutdownMutation.error)}
                </p>
              )}
            </section>

            <Dialog
              open={confirmShutdown}
              onOpenChange={(open) => {
                if (!open && !shutdownMutation.isPending) setConfirmShutdown(false)
              }}
            >
              <DialogContent>
                <DialogHeader>
                  <DialogTitle>Shut down server?</DialogTitle>
                  <DialogDescription>
                    Running and queued jobs will be cancelled. You will need to start the server
                    again to keep using the UI.
                  </DialogDescription>
                </DialogHeader>
                <DialogFooter>
                  <Button
                    type="button"
                    variant="outline"
                    disabled={shutdownMutation.isPending}
                    onClick={() => setConfirmShutdown(false)}
                  >
                    Cancel
                  </Button>
                  <Button
                    type="button"
                    variant="destructive"
                    disabled={shutdownMutation.isPending}
                    onClick={() => shutdownMutation.mutate()}
                  >
                    {shutdownMutation.isPending ? 'Shutting down…' : 'Shut Down'}
                  </Button>
                </DialogFooter>
              </DialogContent>
            </Dialog>
          </Fragment>
        )}
      </div>
    </aside>
  )
}
