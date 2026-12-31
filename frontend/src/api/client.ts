// Types are generated from the backend's OpenAPI: pnpm gen:api (backend must be running)
import type { components } from './schema'

export type ArchitectureInfo = components['schemas']['ArchitectureInfo']
export type ArchitectureVariant = components['schemas']['ArchitectureVariant']
export type SystemSettings = components['schemas']['SystemSettings']
export type Profile = components['schemas']['Profile']
export type ProfileWrite = components['schemas']['ProfileWrite']
export type ProfilePatch = components['schemas']['ProfilePatch']
export type ProfileGeneration = components['schemas']['ProfileGeneration']
export type ProfileSystem = components['schemas']['ProfileSystem']
export type CpuOffloadMode = SystemSettings['cpu_offload']
export type Precision = SystemSettings['compute_dtype']
export type ModelsCatalog = components['schemas']['ModelsCatalog']
export type GenerateParams = components['schemas']['GenerateParams']
export type BatchSeedMode = NonNullable<GenerateParams['batch_seed_mode']>
export type CacheOptions = NonNullable<GenerateParams['cache']>
export type Job = components['schemas']['Job']
export type JobStage = NonNullable<Job['stage']>
export type Timings = components['schemas']['Timings']
export type TimingKey = 'compile' | 'tunable_op' | 'offload'
export type ImageMeta = components['schemas']['ImageMeta']
export type HealthInfo = components['schemas']['HealthInfo']
export type GpuInfo = HealthInfo['gpus'][number]
export type SamplingOptions = components['schemas']['SamplingOptions']
export type LoraRef = components['schemas']['LoraRef']
export type TagList = components['schemas']['TagList']
export type ModelEntry = components['schemas']['ModelEntry']
export type ModelMetaUpdate = components['schemas']['ModelMetaUpdate']
export type HeaderInfo = components['schemas']['HeaderInfo']
export type CivitaiStatus = components['schemas']['CivitaiStatus']
export type CivitaiSearch = components['schemas']['CivitaiSearch']
export type CivitaiModel = components['schemas']['CivitaiModel']
export type ModelDownload = components['schemas']['Download']
export type IdentifyResult = components['schemas']['IdentifyResult']
export type DownloadRequest = components['schemas']['DownloadRequest']
export type VramRequest = components['schemas']['VramRequest']
export type VramEstimate = components['schemas']['VramEstimate']

export const SAMPLING_OPTION_KEYS = [
  'shift',
  'clip_skip',
  'prediction',
  'cfg_rescale',
  'a1111_prompt',
  'skip_layers',
  'slg_layers',
  'slg_scale',
  'skip_layer_start',
  'skip_layer_stop',
] as const satisfies readonly (keyof SamplingOptions)[]

/** Names this tab in its requests; /api/events messages caused by them carry it as `origin`. Not
 * crypto.randomUUID: that needs a secure context, which plain-HTTP LAN access is not. */
export const CLIENT_ID = Math.random().toString(36).slice(2)

async function api<T>(path: string, init?: RequestInit, nullIfMissing = false): Promise<T> {
  const headers = new Headers(init?.headers)
  headers.set('X-Client-Id', CLIENT_ID)
  const res = await fetch(`/api${path}`, { ...init, headers })
  if (nullIfMissing && res.status === 404) return null as T
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`)
  if (res.status === 204) return undefined as T
  return res.json()
}

const jsonInit = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
})

export const signIn = (token: string) =>
  api<void>('/auth', { method: 'POST', headers: { Authorization: `Bearer ${token}` } })
export const getHealth = () => api<HealthInfo>('/health')
export const getSettings = () => api<SystemSettings>('/settings')
export const updateSettings = (s: SystemSettings) => api<SystemSettings>('/settings', jsonInit('PUT', s))
export const getProfiles = () => api<Profile[]>('/profiles')
export const createProfile = (body: ProfileWrite) => api<Profile>('/profiles', jsonInit('POST', body))
export const replaceProfile = (id: string, body: ProfileWrite) =>
  api<Profile>(`/profiles/${encodeURIComponent(id)}`, jsonInit('PUT', body))
export const patchProfile = (id: string, body: ProfilePatch) =>
  api<Profile>(`/profiles/${encodeURIComponent(id)}`, jsonInit('PATCH', body))
export const deleteProfile = (id: string) =>
  api<void>(`/profiles/${encodeURIComponent(id)}`, { method: 'DELETE' })
export const collectGarbage = () => api<void>('/gc', { method: 'POST' })
export const shutdownServer = () => api<void>('/server', { method: 'DELETE' })
export const getModels = () => api<ModelsCatalog>('/models')
export const estimateVram = (r: VramRequest) => api<VramEstimate | null>('/vram-estimate', jsonInit('POST', r))
export const getDanbooruTags =() => api<TagList>('/tags/danbooru')
export const refreshDanbooruTags = () => api<TagList>('/tags/danbooru', { method: 'POST' })
export const getImages = () => api<ImageMeta[]>('/images')
export const deleteImage = (id: string) => api<void>(`/images/${id}`, { method: 'DELETE' })
export const getJob = (id: string) => api<Job | null>(`/jobs/${id}`, undefined, true)
export const cancelJob = (id: string) => api<Job>(`/jobs/${id}`, { method: 'DELETE' })
export const createJob = (p: GenerateParams, calibrate = false) =>
  api<Job>(`/jobs?calibrate=${calibrate}`, jsonInit('POST', p))

const modelQuery = (m: Pick<ModelEntry, 'folder' | 'name'>) =>
  new URLSearchParams({ folder: m.folder, name: m.name }).toString()

export const getModelLibrary = () => api<ModelEntry[]>('/models/library')
export const getModelHeader = (m: ModelEntry) => api<HeaderInfo>(`/models/header?${modelQuery(m)}`)
export const updateModelMeta = (m: ModelEntry, meta: ModelMetaUpdate) =>
  api<ModelEntry>(`/models/meta?${modelQuery(m)}`, jsonInit('PUT', meta))
export const modelCoverUrl = (m: ModelEntry) => `/api/models/cover?${modelQuery(m)}&v=${m.cover}`
export const setModelCover = (m: ModelEntry, source: { imageId: string } | { file: Blob }) =>
  'imageId' in source
    ? api<ModelEntry>(`/models/cover?${modelQuery(m)}&image_id=${encodeURIComponent(source.imageId)}`, {
        method: 'PUT',
      })
    : api<ModelEntry>(`/models/cover?${modelQuery(m)}`, { method: 'PUT', body: source.file })
export const deleteModelCover = (m: ModelEntry) =>
  api<ModelEntry>(`/models/cover?${modelQuery(m)}`, { method: 'DELETE' })
export const deleteModelCalibration = (m: ModelEntry) =>
  api<ModelEntry>(`/models/calibration?${modelQuery(m)}`, { method: 'DELETE' })
export const deleteModel = (m: Pick<ModelEntry, 'folder' | 'name'>) =>
  api<void>(`/models?${modelQuery(m)}`, { method: 'DELETE' })
export const identifyModel = (m: ModelEntry) =>
  api<IdentifyResult>(`/models/identify?${modelQuery(m)}`, { method: 'POST' })

export const getCivitaiStatus = () => api<CivitaiStatus>('/civitai')
export const setCivitaiKey = (key: string | null) => api<CivitaiStatus>('/civitai/key', jsonInit('PUT', { key }))
export interface CivitaiQuery {
  query: string
  types: string[]
  baseModels: string[]
  sort: string
  period: string
  nsfw: boolean
}
export const searchCivitai = (q: CivitaiQuery, cursor: string | null) => {
  const p = new URLSearchParams({ query: q.query, sort: q.sort, period: q.period, nsfw: String(q.nsfw) })
  for (const t of q.types) p.append('types', t)
  for (const b of q.baseModels) p.append('base_models', b)
  if (cursor) p.set('cursor', cursor)
  return api<CivitaiSearch>(`/civitai/models?${p}`)
}
export const getDownloads = () => api<ModelDownload[]>('/civitai/downloads')
export const startDownload = (r: DownloadRequest) => api<ModelDownload>('/civitai/downloads', jsonInit('POST', r))
export const cancelDownload = (id: string) => api<ModelDownload>(`/civitai/downloads/${id}`, { method: 'DELETE' })
export const imageUrl = (id: string) => `/api/images/${id}.png`
export const thumbnailUrl = (id: string) => `/api/images/${id}.thumb.webp`
