import type { TFunction } from 'i18next'
import type { CacheOptions, CpuOffloadMode, ModelsCatalog, Profile } from '@/api/client'
import { CPU_OFFLOAD_LABEL_BY_MODE, getPredictionItems } from '@/components/settings/options'
import { CACHE_METHODS, cacheParamValues } from '@/lib/cache'
import { missingFilesForField, type ProfileFieldKey } from '@/lib/profiles'
import { stripSafetensorsExt } from '@/lib/utils'

export function formatArchLabel(
  archId: string | undefined | null,
  catalog: ModelsCatalog | undefined,
  variantId?: string | null,
): string {
  if (!archId) return '—'
  const arch = catalog?.architectures.find((a) => a.id === archId)
  const label = arch?.label ?? archId
  if (!variantId) return label
  const variantLabel = arch?.variants?.find((v) => v.id === variantId)?.label ?? variantId
  return `${label} (${variantLabel})`
}

function truncateText(text: string, max = 48): string {
  const flat = text.replace(/\s+/g, ' ').trim()
  if (!flat) return ''
  return flat.length > max ? `${flat.slice(0, max - 1)}…` : flat
}

function formatBaseModel(
  arch: string | undefined | null,
  components: Record<string, string> | undefined | null,
  catalog: ModelsCatalog | undefined,
  variant?: string | null,
): string {
  const label = formatArchLabel(arch, catalog, variant)
  const entries = components ?? {}
  const archInfo = catalog?.architectures.find((a) => a.id === arch)
  const preferredKeys = archInfo ? archInfo.slots.map((s) => s.key) : ['checkpoint', 'diffusion_model']
  const seen = new Set<string>()
  const names: string[] = []
  for (const key of [...preferredKeys, ...Object.keys(entries)]) {
    if (seen.has(key)) continue
    seen.add(key)
    const file = entries[key]?.trim()
    if (file) names.push(stripSafetensorsExt(file))
  }
  return names.length > 0 ? `${label} · ${names.join(' + ')}` : label
}

function formatLoras(
  loras: ReadonlyArray<{ file: string; weight?: number }> | undefined | null,
  t: TFunction,
): string {
  if (!loras || loras.length === 0) return t('none')
  return loras.map((l) => `${stripSafetensorsExt(l.file)} (${l.weight ?? 1})`).join(', ')
}

function formatSampler(
  sampler: string | undefined | null,
  scheduler: string | undefined | null,
  t: TFunction,
): string {
  const base = sampler || t('auto')
  return scheduler ? `${base} · ${scheduler}` : base
}

export function formatProfileFieldValue(
  field: ProfileFieldKey,
  value: unknown,
  t: TFunction,
  catalog: ModelsCatalog | undefined,
): string {
  switch (field) {
    case 'base_model': {
      const v = value as {
        architecture?: string | null
        variant?: string | null
        components?: Record<string, string> | null
      } | null
      return formatBaseModel(v?.architecture, v?.components, catalog, v?.variant)
    }
    case 'loras':
      return formatLoras(value as ReadonlyArray<{ file: string; weight?: number }> | null, t)
    case 'dimensions': {
      const v = value as { width?: number | null; height?: number | null } | null
      if (!v || (v.width == null && v.height == null)) return '—'
      return `${v.width ?? '—'} × ${v.height ?? '—'}`
    }
    case 'prompt':
    case 'negative_prompt': {
      const s = typeof value === 'string' ? truncateText(value, 60) : ''
      return s || t('noneParen')
    }
    case 'a1111_prompt':
    case 'torch_compile':
    case 'quant_matmul':
    case 'int8_attention':
    case 'lora_fuse':
    case 'tunable_op':
    case 'fast_safetensors':
    case 'cpu_rng':
      return typeof value === 'boolean' ? t(value ? 'on' : 'off') : '—'
    case 'sampler': {
      const v = value as { sampler?: string | null; scheduler?: string | null } | null
      return formatSampler(v?.sampler, v?.scheduler, t)
    }
    case 'seed':
      return value == null ? t('random') : String(value)
    case 'batch_seed_mode':
      if (value === 'random') return t('seedModeRandom')
      if (value === 'increment') return t('seedModeIncrement')
      return '—'
    case 'cache': {
      const v = value as CacheOptions | null
      if (!v) return t('off')
      const params = cacheParamValues(v).map((p) => `${t(p.labelKey)} ${p.value}`)
      return [CACHE_METHODS[v.method].label, ...params].join(' · ')
    }
    case 'prediction':
      return getPredictionItems(t).find((item) => item.value === value)?.label ?? '—'
    case 'skip_layers': {
      const v = value as {
        skip_layers?: number[] | null
        slg_layers?: number[] | null
        slg_scale?: number | null
        skip_layer_start?: number | null
        skip_layer_stop?: number | null
      } | null
      if (
        !v ||
        (v.skip_layers == null &&
          v.slg_layers == null &&
          v.slg_scale == null &&
          v.skip_layer_start == null &&
          v.skip_layer_stop == null)
      ) {
        return '—'
      }
      const skip = v.skip_layers?.length ? v.skip_layers.join(',') : t('none')
      let slg = ''
      if (v.slg_layers?.length) slg = ` · SLG ${v.slg_layers.join(',')} (×${v.slg_scale ?? 0})`
      else if (v.slg_scale != null && v.slg_scale !== 0) slg = ` · SLG ${t('none')} (×${v.slg_scale})`
      return `${skip}${slg} (${v.skip_layer_start ?? 0}–${v.skip_layer_stop ?? 1})`
    }
    case 'cpu_offload': {
      const mode = value as CpuOffloadMode | null
      return mode && mode in CPU_OFFLOAD_LABEL_BY_MODE ? t(CPU_OFFLOAD_LABEL_BY_MODE[mode]) : '—'
    }
    case 'vae_tiling': {
      const v = value as { vae_tiling?: boolean | null; vae_tile_size?: number | null } | null
      if (!v || (v.vae_tiling == null && v.vae_tile_size == null)) return '—'
      if (v.vae_tiling == null) return String(v.vae_tile_size)
      const state = t(v.vae_tiling ? 'on' : 'off')
      return v.vae_tile_size != null ? `${state} (${v.vae_tile_size})` : state
    }
    case 'compute_dtype':
    case 'vae_dtype':
      return value === 'auto' ? t('auto') : String(value ?? '—')
    case 'device_index':
      return value == null ? t('auto') : `GPU ${String(value)}`
    default:
      return value == null ? '—' : String(value)
  }
}

export function profileMatchesQuery(
  p: Profile,
  query: string,
  catalog: ModelsCatalog | undefined,
): boolean {
  const q = query.trim().toLowerCase()
  if (!q) return true
  const hay = [
    p.name,
    p.notes,
    p.generation.architecture ?? '',
    p.generation.variant ?? '',
    formatArchLabel(p.generation.architecture, catalog, p.generation.variant),
    ...Object.values(p.generation.components ?? {}),
    ...(p.generation.loras ?? []).map((l) => l.file),
  ]
  return hay.some((s) => s.toLowerCase().includes(q))
}

export function formatProfileSummary(profile: Profile, t: TFunction): string | null {
  const g = profile.generation
  const s = profile.system
  const parts: string[] = []
  const primary =
    g.components?.checkpoint ||
    g.components?.diffusion_model ||
    Object.values(g.components ?? {}).find((v) => v.trim())
  if (primary) {
    parts.push(stripSafetensorsExt(primary))
  }
  if (g.width != null || g.height != null) {
    parts.push(`${g.width ?? '—'}×${g.height ?? '—'}`)
  }
  if (g.steps != null) {
    parts.push(`${g.steps} ${t('steps')}`)
  }
  if (parts.length < 3 && g.loras?.length) {
    parts.push(
      g.loras.length === 1
        ? stripSafetensorsExt(g.loras[0].file)
        : `${g.loras.length} LoRA`,
    )
  }
  if (parts.length < 3 && g.prompt) {
    const snippet = truncateText(g.prompt, 28)
    if (snippet) parts.push(snippet)
  }
  if (parts.length === 0 && s.cpu_offload && s.cpu_offload in CPU_OFFLOAD_LABEL_BY_MODE) {
    parts.push(t(CPU_OFFLOAD_LABEL_BY_MODE[s.cpu_offload]))
  }
  return parts.length > 0 ? parts.slice(0, 3).join(' · ') : null
}

export function profileHasMissingFiles(
  profile: Profile,
  catalog: ModelsCatalog | undefined,
): boolean {
  const arch = profile.generation.architecture ?? undefined
  return (
    missingFilesForField('base_model', arch, profile.generation.components ?? undefined, undefined, catalog).length > 0 ||
    missingFilesForField('loras', arch, undefined, profile.generation.loras ?? undefined, catalog).length > 0
  )
}
