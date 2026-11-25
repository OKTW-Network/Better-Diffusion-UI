import { ArrowLeftRight, Dices, Moon, Sun } from 'lucide-react'
import type { GenerateParams } from '@/api/client'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Slider } from '@/components/ui/slider'
import { cn } from '@/lib/utils'

interface SettingsSidebarProps {
  params: GenerateParams
  onChange: <K extends keyof GenerateParams>(k: K, v: GenerateParams[K]) => void
  onSizeChange: (w: number, h: number) => void
  models: string[]
  gpuName: string | null | undefined
  healthError: boolean
  highlightedField: string | null
  darkMode: boolean
  onToggleDarkMode: () => void
  compact?: boolean
  className?: string
}

const SIZE_PRESETS: Array<{ label: string; w: number; h: number }> = [
  { label: '1:1', w: 1024, h: 1024 },
  { label: '3:4', w: 768, h: 1024 },
  { label: '4:3', w: 1024, h: 768 },
  { label: '9:16', w: 576, h: 1024 },
  { label: '16:9', w: 1024, h: 576 },
  { label: '512²', w: 512, h: 512 },
]

const first = (v: number | readonly number[]) => (typeof v === 'number' ? v : v[0])

const clampDimension = (n: number) => {
  const clamped = Math.min(2048, Math.max(256, Number.isFinite(n) ? n : 1024))
  return Math.round(clamped / 8) * 8
}

export function SettingsSidebar({
  params,
  onChange,
  onSizeChange,
  models,
  gpuName,
  healthError,
  highlightedField,
  darkMode,
  onToggleDarkMode,
  compact = false,
  className,
}: SettingsSidebarProps) {
  const hl = (field: string) =>
    highlightedField === field || highlightedField === 'all'
      ? 'ring-2 ring-primary/70 rounded-lg p-1.5 -m-1.5 transition-all'
      : 'transition-all'

  return (
    <aside
      aria-label="Generation settings"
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
            <span
              className={cn(
                'size-1.5 shrink-0 rounded-full',
                gpuName
                  ? 'bg-emerald-500'
                  : healthError
                    ? 'bg-destructive'
                    : 'bg-amber-500',
              )}
            />
            <span className="truncate">
              {gpuName ?? (healthError ? 'Backend offline' : 'Connecting…')}
            </span>
          </div>
        </div>

        <Button
          type="button"
          variant="ghost"
          size="icon-sm"
          onClick={onToggleDarkMode}
          title={darkMode ? 'Switch to light mode' : 'Switch to dark mode'}
          aria-label="Toggle theme"
        >
          {darkMode ? <Sun /> : <Moon />}
        </Button>
      </header>

      <div className="thin-scrollbar flex min-h-0 flex-1 flex-col gap-5 overflow-y-auto p-4">
        <section className={cn('grid gap-2', hl('model'))}>
          <Label htmlFor="settings-model" className="text-xs text-muted-foreground">
            Model (Hugging Face repo)
          </Label>
          <Input
            id="settings-model"
            list="settings-models"
            value={params.model}
            onChange={(e) => onChange('model', e.target.value)}
            className="font-mono text-xs"
          />
          <datalist id="settings-models">
            {models.map((m) => (
              <option key={m} value={m} />
            ))}
          </datalist>
          {models.length > 0 && (
            <div className="flex flex-wrap gap-1">
              {models.map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => onChange('model', m)}
                  className={cn(
                    'max-w-full truncate rounded-md border px-2 py-0.5 font-mono text-[11px] transition-colors',
                    params.model === m
                      ? 'border-primary bg-primary/10 text-foreground'
                      : 'border-border/70 bg-background/60 text-muted-foreground hover:text-foreground',
                  )}
                >
                  {m}
                </button>
              ))}
            </div>
          )}
        </section>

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
                  onClick={() => onSizeChange(preset.w, preset.h)}
                  className={cn('tabular-nums', active && 'border-primary/50 font-semibold')}
                >
                  {preset.label}
                </Button>
              )
            })}
          </div>

          <div className="flex items-end gap-1.5">
            <div className="grid flex-1 gap-1">
              <Label htmlFor="settings-width" className="text-[11px] text-muted-foreground">
                Width
              </Label>
              <Input
                id="settings-width"
                type="number"
                min={256}
                max={2048}
                step={64}
                value={params.width}
                onChange={(e) => {
                  const v = e.target.valueAsNumber
                  if (Number.isFinite(v)) onChange('width', v)
                }}
                onBlur={(e) => onChange('width', clampDimension(e.target.valueAsNumber))}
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
              className="mb-0.5 shrink-0"
            >
              <ArrowLeftRight />
            </Button>

            <div className="grid flex-1 gap-1">
              <Label htmlFor="settings-height" className="text-[11px] text-muted-foreground">
                Height
              </Label>
              <Input
                id="settings-height"
                type="number"
                min={256}
                max={2048}
                step={64}
                value={params.height}
                onChange={(e) => {
                  const v = e.target.valueAsNumber
                  if (Number.isFinite(v)) onChange('height', v)
                }}
                onBlur={(e) => onChange('height', clampDimension(e.target.valueAsNumber))}
                className="tabular-nums"
              />
            </div>
          </div>
        </section>

        <section className={cn('grid gap-2.5', hl('steps'))}>
          <div className="flex items-center justify-between gap-2">
            <Label htmlFor="settings-steps" className="text-xs text-muted-foreground">
              Steps
            </Label>
            <Input
              id="settings-steps"
              type="number"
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
              className="h-7 w-16 text-right tabular-nums"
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
            <Label htmlFor="settings-cfg" className="text-xs text-muted-foreground">
              CFG Scale
            </Label>
            <Input
              id="settings-cfg"
              type="number"
              min={0}
              max={30}
              step={0.5}
              value={params.cfg}
              onChange={(e) => {
                const v = e.target.valueAsNumber
                if (Number.isFinite(v)) onChange('cfg', v)
              }}
              onBlur={(e) => {
                const v = e.target.valueAsNumber
                const next = Math.min(30, Math.max(0, Number.isFinite(v) ? v : 0))
                onChange('cfg', next)
              }}
              className="h-7 w-16 text-right tabular-nums"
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
            <Label htmlFor="settings-seed" className="text-xs text-muted-foreground">
              Seed
            </Label>
            <Button
              type="button"
              variant="ghost"
              size="xs"
              onClick={() => onChange('seed', null)}
              className="gap-1 text-muted-foreground hover:text-foreground"
            >
              <Dices className="size-3" />
              Random
            </Button>
          </div>
          <Input
            id="settings-seed"
            type="number"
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
            className="font-mono text-xs tabular-nums"
          />
        </section>
      </div>
    </aside>
  )
}
