import {
  Box,
  Cpu,
  FileText,
  Layers,
  LayoutGrid,
  Maximize2,
  SlidersHorizontal,
  Zap,
  type LucideIcon,
} from 'lucide-react'
import type { ProfileFieldKey, ProfileGroupId } from '@/lib/profiles'

export const PROFILE_GROUP_ICONS: Record<ProfileGroupId, LucideIcon> = {
  model: Box,
  lora: Layers,
  prompt: FileText,
  dimensions: Maximize2,
  sampling: SlidersHorizontal,
  cache: Zap,
  batch: LayoutGrid,
  system: Cpu,
}

export const MONO_PREVIEW_FIELDS: ReadonlySet<ProfileFieldKey> = new Set<ProfileFieldKey>([
  'base_model',
  'loras',
  'dimensions',
  'sampler',
  'steps',
  'cfg',
  'seed',
  'cfg_rescale',
  'shift',
  'skip_layers',
  'batch_size',
  'batch_count',
  'vae_tiling',
  'compute_dtype',
  'vae_dtype',
  'device_index',
])
