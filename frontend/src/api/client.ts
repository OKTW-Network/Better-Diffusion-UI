// Types are generated from the backend's OpenAPI: pnpm gen:api (backend must be running)
import type { components } from './schema'

export type ArchitectureInfo = components['schemas']['ArchitectureInfo']
export type SystemSettings = components['schemas']['SystemSettings']
export type CpuOffloadMode = SystemSettings['cpu_offload']
export type ModelsCatalog = components['schemas']['ModelsCatalog']
export type GenerateParams = components['schemas']['GenerateParams']
export type Job = components['schemas']['Job']
export type ImageMeta = components['schemas']['ImageMeta']
export type DeviceInfo = components['schemas']['DeviceInfo']
export type SamplingOptions = components['schemas']['SamplingOptions']
export type LoraRef = components['schemas']['LoraRef']
export type TagList = components['schemas']['TagList']

export const SAMPLING_OPTION_KEYS = [
  'shift',
  'clip_skip',
  'prediction',
  'cfg_rescale',
  'skip_layers',
  'slg_layers',
  'slg_scale',
  'skip_layer_start',
  'skip_layer_stop',
] as const satisfies readonly (keyof SamplingOptions)[]

export const FINAL: Job['status'][] = ['done', 'error', 'cancelled']

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, init)
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`)
  if (res.status === 204) return undefined as T
  return res.json()
}

export const signIn = (token: string) =>
  api<void>('/auth', { method: 'POST', headers: { Authorization: `Bearer ${token}` } })
export const getHealth = () => api<DeviceInfo>('/health')
export const getSettings = () => api<SystemSettings>('/settings')
export const updateSettings = (s: SystemSettings) =>
  api<SystemSettings>('/settings', {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(s),
  })
export const collectGarbage = () => api<void>('/gc', { method: 'POST' })
export const shutdownServer = () => api<void>('/server', { method: 'DELETE' })
export const getModels = () => api<ModelsCatalog>('/models')
export const getDanbooruTags = () => api<TagList>('/tags/danbooru')
export const refreshDanbooruTags = () => api<TagList>('/tags/danbooru', { method: 'POST' })
export const getImages = () => api<ImageMeta[]>('/images')
export const deleteImage = (id: string) => api<void>(`/images/${id}`, { method: 'DELETE' })
export const getJob = async (id: string): Promise<Job | null> => {
  const res = await fetch(`/api/jobs/${id}`)
  if (res.status === 404) return null
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`)
  return res.json()
}
export const cancelJob = (id: string) => api<Job>(`/jobs/${id}`, { method: 'DELETE' })
export const createJob = (p: GenerateParams) =>
  api<Job>('/jobs', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(p),
  })
export const jobEventsUrl = (id: string) => `/api/jobs/${id}/events`
export const imageUrl = (id: string) => `/api/images/${id}.png`
