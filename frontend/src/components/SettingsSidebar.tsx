import { useEffect, useId, useState, type ReactNode } from 'react'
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
  type LoraRef,
  type ModelsCatalog,
  type SamplingOptions,
  type SystemSettings,
} from '@/api/client'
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
import { Switch } from '@/components/ui/switch'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'
import { availableSamplers, availableSchedules, clampDimension, clampSeed, cn } from '@/lib/utils'
import type { SettingsTab } from '@/types'

interface SettingsSidebarProps {
  params: GenerateParams
  onChange: <K extends keyof GenerateParams>(k: K, v: GenerateParams[K]) => void
  onSizeChange: (w: number, h: number) => void
  catalog: ModelsCatalog | undefined
  onRefreshModels: () => void
  isRefreshingModels: boolean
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

const TAB_PANEL_CLASS =
  'thin-scrollbar flex min-h-0 flex-1 flex-col gap-5 overflow-y-auto px-5 py-4 text-base focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset desktop:p-4'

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
  return (
    <section className={cn('grid gap-2.5', className)}>
      <div className="flex items-center justify-between gap-2">
        <Label htmlFor={id} className="text-xs text-muted-foreground">
          {label}
        </Label>
        <NumberField
          id={id}
          min={min}
          max={max}
          step={step}
          value={value}
          disabled={disabled}
          onValueChange={(v) => v !== null && onChange(v)}
          onValueCommitted={(v) => v === null && onChange(min)}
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
  const addable = files.filter((f) => !loras.some((l) => l.file === f))
  const addItems = [
    { value: '', label: files.length ? 'Add LoRA…' : 'No LoRA files found' },
    ...addable.map((file) => ({ value: file, label: file })),
  ]
  const update = (i: number, weight: number) =>
    onChange(loras.map((l, j) => (j === i ? { ...l, weight } : l)))

  return (
    <div className="grid min-w-0 grid-cols-1 gap-2">
      <Label htmlFor={`${id}-lora-add`} className="text-[11px] text-muted-foreground">
        LoRA <span className="ml-1 opacity-70">(Optional)</span>
      </Label>
      {loras.map((lora, i) => (
        <div key={lora.file} className="grid grid-cols-1 gap-0.5">
          <div className="flex min-w-0 items-center gap-1">
            <span
              className={cn(
                'min-w-0 flex-1 truncate text-xs',
                !files.includes(lora.file) && 'text-destructive',
              )}
              title={files.includes(lora.file) ? lora.file : `${lora.file} (missing)`}
            >
              {lora.file.replace(/\.safetensors$/i, '')}
            </span>
            <Button
              type="button"
              variant="ghost"
              size="icon-xs"
              title={`Remove ${lora.file}`}
              aria-label={`Remove ${lora.file}`}
              className="size-9 text-muted-foreground"
              onClick={() => onChange(loras.filter((_, j) => j !== i))}
            >
              <X className="size-3" />
            </Button>
          </div>
          <div className="flex items-center gap-2">
            <Slider
              aria-label={`${lora.file} strength`}
              min={-1}
              max={2}
              step={0.05}
              value={[Math.min(2, Math.max(-1, lora.weight ?? 1))]}
              onValueChange={(v) => update(i, first(v))}
              className="mr-1 flex-1"
            />
            <NumberField
              aria-label={`${lora.file} strength`}
              min={-4}
              max={4}
              step={0.05}
              value={lora.weight ?? 1}
              onValueChange={(v) => v !== null && update(i, v)}
              onValueCommitted={(v) => v === null && update(i, 0)}
              className="h-8! w-14 px-1.5 py-0 text-right text-sm tabular-nums desktop:h-6! desktop:text-xs!"
            />
          </div>
        </div>
      ))}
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
    <Collapsible
      open={open}
      onOpenChange={setOpen}
      className="rounded-lg border border-dashed px-3 py-2 data-open:pb-1"
    >
      <CollapsibleTrigger className="group/advanced flex w-full cursor-pointer items-center justify-between gap-2 rounded text-xs text-muted-foreground outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring">
        Advanced options
        <span className="flex items-center gap-1.5 text-[11px]">
          {changed > 0 && !open && `${changed} changed`}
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
  const resetShutdown = shutdownMutation.reset
  useEffect(() => {
    if (!healthError) resetShutdown()
  }, [healthError, resetShutdown])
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

  const gpuOptions = [
    { value: 'auto', label: 'Auto' },
    ...(deviceInfo?.gpus ?? []).map((g) => ({
      value: String(g.index),
      label: `${g.index}: ${g.name} (${(g.memory / 2 ** 30).toFixed(0)} GB${g.integrated ? ', integrated' : ''})`,
    })),
  ]

  let statusDotClass = 'bg-amber-500'
  let statusLabel = 'Connecting…'
  if (healthError) {
    statusDotClass = 'bg-destructive'
    statusLabel = 'Backend offline'
  } else if (deviceInfo) {
    statusDotClass = 'bg-emerald-500'
    statusLabel = gpuName ?? 'No GPU'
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
            <span className="truncate">{statusLabel}</span>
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

      <Tabs
        value={activeTab}
        onValueChange={(v) => onTabChange(v as SettingsTab)}
        className="min-h-0 flex-1 gap-0"
      >
        <div className="shrink-0 border-b px-3 py-2">
          <TabsList activateOnFocus aria-label="Settings sections" className="grid h-auto! w-full grid-cols-2 gap-1 p-1">
            <TabsTrigger value="generation" className="py-2 text-xs desktop:py-1">
              <SlidersHorizontal className="size-3.5" />
              Generation
            </TabsTrigger>
            <TabsTrigger value="system" className="py-2 text-xs desktop:py-1">
              <Settings className="size-3.5" />
              System
            </TabsTrigger>
          </TabsList>
        </div>

        <TabsContent value="generation" className={TAB_PANEL_CLASS}>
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
            const downloadable = (slot.default_files ?? []).filter((f) => !folderFiles.includes(f))
            const selected = params.components?.[slot.key] ?? ''
            const isMissingCustom =
              Boolean(selected) && !folderFiles.includes(selected) && !downloadable.includes(selected)
            const headItems = [
              { value: '', label: slot.required ? 'Select .safetensors…' : 'Built-in / None' },
              ...(isMissingCustom ? [{ value: selected, label: `${selected} (missing)` }] : []),
            ]
            const groups = [
              { label: 'Local', files: folderFiles },
              { label: 'Auto-download', files: downloadable },
            ].filter((g) => g.files.length)
            const slotItems = [
              ...headItems,
              ...groups.flatMap((g) => g.files.map((file) => ({ value: file, label: file }))),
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
                  checkpoint marker.{' '}
                  {[
                    ...(activeArch?.v_pred_unsupported_samplers ?? []),
                    ...(activeArch?.v_pred_unsupported_schedules ?? []),
                  ].join(' / ')}{' '}
                  can't run v-prediction models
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

          <ToggleGroup
            aria-label="Size presets"
            variant="outline"
            size="sm"
            spacing={1.5}
            value={SIZE_PRESETS.filter((p) => p.w === params.width && p.h === params.height).map(
              (p) => p.label,
            )}
            onValueChange={(v) => {
              const preset = SIZE_PRESETS.find((p) => p.label === v[0])
              if (preset) onSizeChange(preset.w, preset.h)
            }}
            className="grid w-full grid-cols-3"
          >
            {SIZE_PRESETS.map((preset) => {
              const active = params.width === preset.w && params.height === preset.h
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

          <div className="flex items-end gap-1.5">
            <div className="grid flex-1 gap-1">
              <Label htmlFor={`${id}-width`} className="text-[11px] text-muted-foreground">
                Width
              </Label>
              <NumberField
                id={`${id}-width`}
                min={256}
                max={2048}
                step={dimMultiple}
                snapOnStep
                value={params.width}
                onValueChange={(v) => v !== null && onChange('width', v)}
                onValueCommitted={(v) => onChange('width', clampDimension(v ?? NaN, dimMultiple))}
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
              <NumberField
                id={`${id}-height`}
                min={256}
                max={2048}
                step={dimMultiple}
                snapOnStep
                value={params.height}
                onValueChange={(v) => v !== null && onChange('height', v)}
                onValueCommitted={(v) => onChange('height', clampDimension(v ?? NaN, dimMultiple))}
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
            <NumberField
              id={`${id}-steps`}
              min={1}
              max={150}
              value={params.steps}
              onValueChange={(v) => v !== null && onChange('steps', v)}
              onValueCommitted={(v) => v === null && onChange('steps', 1)}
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
            <NumberField
              id={`${id}-cfg`}
              min={0}
              max={30}
              step={0.5}
              value={params.cfg}
              onValueChange={(v) => v !== null && onChange('cfg', v)}
              onValueCommitted={(v) => v === null && onChange('cfg', 0)}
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
            inputMode="numeric"
            placeholder="Random"
            value={params.seed ?? ''}
            onChange={(e) => {
              const digits = e.target.value.replace(/\D/g, '')
              onChange('seed', digits ? clampSeed(digits) : null)
            }}
            onKeyDown={(e) => {
              if (e.key === 'Enter') e.currentTarget.blur()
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
                    Zero-based DiT block indices
                    {Number.isFinite(maxLayers) ? ` (0–${maxLayers - 1})` : ''}, comma separated.
                    SLG runs only with layers and a scale above 0. Start / End limit both to that
                    fraction of the steps
                  </p>
                </section>
              )}
          </AdvancedOptions>
        )}
        </TabsContent>

        <TabsContent value="system" className={TAB_PANEL_CLASS}>
            <GroupHeading>Device</GroupHeading>
            <section className="grid gap-1.5">
              <Label htmlFor={`${id}-device`} className="text-xs text-muted-foreground">
                GPU
              </Label>
              <Select
                value={
                  deviceInfo?.gpus.some((g) => g.index === systemSettings.device_index)
                    ? String(systemSettings.device_index)
                    : 'auto'
                }
                items={gpuOptions}
                disabled={settingsDisabled || !deviceInfo?.gpus.length}
                onValueChange={(v) => {
                  if (!v) return
                  onSystemSettingsChange({
                    ...systemSettings,
                    device_index: v === 'auto' ? null : Number(v),
                  })
                }}
              >
                <SelectTrigger id={`${id}-device`}>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {gpuOptions.map((opt) => (
                    <SelectItem key={opt.value} value={opt.value}>
                      {opt.label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              <p className="text-[11px] text-muted-foreground">
                Auto picks the discrete GPU with the most memory
              </p>
            </section>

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
                <NumberField
                  id={`${id}-vae-tile-size`}
                  min={256}
                  max={2048}
                  step={64}
                  snapOnStep
                  value={systemSettings.vae_tile_size}
                  disabled={settingsDisabled || !systemSettings.vae_tiling}
                  onValueCommitted={(v) => {
                    const next = clampDimension(v ?? NaN, 64)
                    if (next !== systemSettings.vae_tile_size) {
                      onSystemSettingsChange({ ...systemSettings, vae_tile_size: next })
                    }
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
                <Label htmlFor={`${id}-lora-fuse`} className="text-xs text-muted-foreground">
                  Fuse LoRA
                </Label>
                <Switch
                  id={`${id}-lora-fuse`}
                  checked={systemSettings.lora_fuse}
                  disabled={settingsDisabled}
                  onCheckedChange={(checked) =>
                    onSystemSettingsChange({ ...systemSettings, lora_fuse: checked })
                  }
                />
              </div>
              <p className="text-[11px] text-muted-foreground">
                Merge LoRAs into the model weights when it loads, so they add no time per step. Changing
                a LoRA strength reloads the model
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

            <section className="grid gap-1.5">
              <div className="flex items-center justify-between gap-2">
                <Label htmlFor={`${id}-fast-safetensors`} className="text-xs text-muted-foreground">
                  Fast Model Loading
                </Label>
                <Switch
                  id={`${id}-fast-safetensors`}
                  checked={systemSettings.fast_safetensors}
                  disabled={settingsDisabled}
                  onCheckedChange={(checked) =>
                    onSystemSettingsChange({ ...systemSettings, fast_safetensors: checked })
                  }
                />
              </div>
              <p className="text-[11px] text-muted-foreground">
                Read model files with parallel reads that bypass the OS file cache, up to several times
                faster from fast SSDs. Turn off to use memory-mapped loading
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
              <span className="text-xs text-muted-foreground">System Info</span>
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

            <AlertDialog
              open={confirmShutdown}
              onOpenChange={(open) => {
                if (!open && !shutdownMutation.isPending) setConfirmShutdown(false)
              }}
            >
              <AlertDialogContent>
                <AlertDialogHeader>
                  <AlertDialogTitle>Shut down server?</AlertDialogTitle>
                  <AlertDialogDescription>
                    Running and queued jobs will be cancelled. You will need to start the server
                    again to keep using the UI.
                  </AlertDialogDescription>
                </AlertDialogHeader>
                <AlertDialogFooter>
                  <AlertDialogCancel disabled={shutdownMutation.isPending}>Cancel</AlertDialogCancel>
                  <AlertDialogAction
                    variant="destructive"
                    disabled={shutdownMutation.isPending}
                    onClick={() => shutdownMutation.mutate()}
                  >
                    {shutdownMutation.isPending ? 'Shutting down…' : 'Shut Down'}
                  </AlertDialogAction>
                </AlertDialogFooter>
              </AlertDialogContent>
            </AlertDialog>
        </TabsContent>
      </Tabs>
    </aside>
  )
}
