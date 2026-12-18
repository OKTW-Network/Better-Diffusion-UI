import type { ModelEntry } from '@/api/client'

export const HEALTH_KEY = ['health'] as const
export const SETTINGS_KEY = ['settings'] as const
export const MODELS_KEY = ['models'] as const
export const IMAGES_KEY = ['images'] as const
export const LIBRARY_KEY = ['model-library'] as const
export const DOWNLOADS_KEY = ['civitai-downloads'] as const
export const CIVITAI_STATUS_KEY = ['civitai-status'] as const
export const DANBOORU_KEY = ['danbooru-tags'] as const

export const civitaiSearchKey = (query: unknown) => ['civitai-search', query] as const
export const modelHeaderKey = (entry: Pick<ModelEntry, 'folder' | 'name'>) =>
  ['model-header', `${entry.folder}/${entry.name}`] as const
