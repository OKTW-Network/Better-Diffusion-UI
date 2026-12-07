import { useEffect, useId, useState, type ReactNode } from 'react'
import { useMutation } from '@tanstack/react-query'
import { Power, Trash2 } from 'lucide-react'
import {
  collectGarbage,
  shutdownServer,
  type CpuOffloadMode,
  type DeviceInfo,
  type ModelsCatalog,
  type SystemSettings,
} from '@/api/client'
import { GroupHeading } from '@/components/GenerationSettingsTab'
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
import { Label } from '@/components/ui/label'
import { NumberField } from '@/components/ui/number-field'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { Switch } from '@/components/ui/switch'
import { clampDimension } from '@/lib/utils'

interface SystemSettingsTabProps {
  catalog: ModelsCatalog | undefined
  deviceInfo: DeviceInfo | undefined
  healthError: boolean
  systemSettings: SystemSettings
  onSystemSettingsChange: (next: SystemSettings) => void
  settingsDisabled: boolean
  settingsError: string | null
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

function SwitchSetting({
  id,
  label,
  checked,
  disabled,
  description,
  onCheckedChange,
  children,
}: {
  id: string
  label: string
  checked: boolean
  disabled: boolean
  description: ReactNode
  onCheckedChange: (checked: boolean) => void
  children?: ReactNode
}) {
  return (
    <section className="grid gap-1.5">
      <div className="flex items-center justify-between gap-2">
        <Label htmlFor={id} className="text-xs text-muted-foreground">
          {label}
        </Label>
        <Switch
          id={id}
          checked={checked}
          disabled={disabled}
          onCheckedChange={onCheckedChange}
        />
      </div>
      <p className="text-[11px] text-muted-foreground">{description}</p>
      {children}
    </section>
  )
}

export function SystemSettingsTab({
  catalog,
  deviceInfo,
  healthError,
  systemSettings,
  onSystemSettingsChange,
  settingsDisabled,
  settingsError,
}: SystemSettingsTabProps) {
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

  const activeOffload =
    CPU_OFFLOAD_OPTIONS.find((opt) => opt.value === systemSettings.cpu_offload) ??
    CPU_OFFLOAD_OPTIONS[0]

  return (
    <>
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
      <SwitchSetting
        id={`${id}-torch-compile`}
        label="torch.compile"
        checked={torchCompile}
        disabled={settingsDisabled || noTriton}
        onCheckedChange={(checked) =>
          onSystemSettingsChange({ ...systemSettings, torch_compile: checked })
        }
        description={
          <>
            Compile the model into optimized GPU code for faster generation. The first image at each
            size is slower while it compiles
            {noTriton && '. Unavailable: Triton is not installed or does not support this GPU'}
          </>
        }
      />

      <SwitchSetting
        id={`${id}-quant-matmul`}
        label="INT8 / FP8 Matmul"
        checked={torchCompile && systemSettings.quant_matmul}
        disabled={settingsDisabled || !torchCompile}
        onCheckedChange={(checked) =>
          onSystemSettingsChange({ ...systemSettings, quant_matmul: checked })
        }
        description="Run quantized models with INT8 / FP8 math instead of restoring bf16 weights. Faster, with slightly different images. FP8 needs RTX 40 or newer on NVIDIA, RDNA4 on AMD. Requires torch.compile"
      />

      <SwitchSetting
        id={`${id}-lora-fuse`}
        label="Fuse LoRA"
        checked={systemSettings.lora_fuse}
        disabled={settingsDisabled}
        onCheckedChange={(checked) =>
          onSystemSettingsChange({ ...systemSettings, lora_fuse: checked })
        }
        description="Merge LoRAs into the model weights when it loads, so they add no time per step. Changing a LoRA strength reloads the model"
      />

      <SwitchSetting
        id={`${id}-tunable-op`}
        label="TunableOp"
        checked={systemSettings.tunable_op}
        disabled={settingsDisabled}
        onCheckedChange={(checked) =>
          onSystemSettingsChange({ ...systemSettings, tunable_op: checked })
        }
        description="Benchmark GPU matrix kernels and use the fastest for faster generation. The first image at each size is slower while it benchmarks. NVIDIA/AMD only"
      />

      <SwitchSetting
        id={`${id}-fast-safetensors`}
        label="Fast Model Loading"
        checked={systemSettings.fast_safetensors}
        disabled={settingsDisabled}
        onCheckedChange={(checked) =>
          onSystemSettingsChange({ ...systemSettings, fast_safetensors: checked })
        }
        description="Read model files with parallel reads that bypass the OS file cache, up to several times faster from fast SSDs. Turn off to use memory-mapped loading"
      />

      <GroupHeading>Reproducibility</GroupHeading>
      <SwitchSetting
        id={`${id}-cpu-rng`}
        label="CPU Random"
        checked={systemSettings.cpu_rng}
        disabled={settingsDisabled}
        onCheckedChange={(checked) =>
          onSystemSettingsChange({ ...systemSettings, cpu_rng: checked })
        }
        description="Generate seed noise on the CPU so the same seed gives the same image on any GPU. Off uses the GPU generator"
      >
        {settingsError && <p className="text-[11px] text-destructive">{settingsError}</p>}
      </SwitchSetting>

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
            <span className="truncate font-mono text-[11px]">{deviceInfo?.torch ?? '—'}</span>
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
              Running and queued jobs will be cancelled. You will need to start the server again to
              keep using the UI.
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
    </>
  )
}
