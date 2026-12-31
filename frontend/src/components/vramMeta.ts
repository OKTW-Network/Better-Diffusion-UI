import { Gpu, Info, TriangleAlert } from 'lucide-react'

export const VRAM_LEVELS = {
  unknown: {
    bar: '**:data-[slot=progress-indicator]:bg-muted-foreground',
    fill: 'bg-muted-foreground',
    icon: 'text-muted-foreground',
    Icon: Info,
    message: 'vramUnknown',
  },
  ok: {
    bar: '**:data-[slot=progress-indicator]:bg-emerald-500',
    fill: 'bg-emerald-500',
    icon: '',
    Icon: Gpu,
    message: null,
  },
  near: {
    bar: '**:data-[slot=progress-indicator]:bg-amber-500',
    fill: 'bg-amber-500',
    icon: 'text-amber-500',
    Icon: TriangleAlert,
    message: 'vramNear',
  },
  over: {
    bar: '**:data-[slot=progress-indicator]:bg-destructive',
    fill: 'bg-destructive',
    icon: 'text-destructive',
    Icon: TriangleAlert,
    message: 'vramOver',
  },
} as const
