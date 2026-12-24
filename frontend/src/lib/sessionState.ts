import type { GenerateParams } from '@/api/client'
import type { PromptMode } from '@/components/FloatingPromptBar'
import type { SettingsTab } from '@/components/SettingsSidebar'

const STORAGE_KEY = 'better-diffusion-ui:session-state:v1'

export interface SessionState {
  params: GenerateParams
  lockedRatio: number | null
  promptMode: PromptMode
  showNegative: boolean
  settingsTab: SettingsTab
  darkMode?: boolean
  jobId?: string
}

export function loadSessionState(): SessionState {
  const base: SessionState = {
    params: {
      architecture: 'sdxl',
      components: {},
      prompt: '',
      negative_prompt: '',
      width: 1024,
      height: 1024,
      steps: 25,
      cfg: 7,
      sampler: 'Euler a',
      seed: null,
      batch_size: 1,
      batch_count: 1,
      batch_seed_mode: 'increment',
      cache: null,
    },
    lockedRatio: null,
    promptMode: 'default',
    showNegative: false,
    settingsTab: 'generation',
  }
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY)
    if (!raw) return base
    const saved = JSON.parse(raw) as Partial<SessionState> | null
    if (!saved || typeof saved !== 'object' || Array.isArray(saved)) return base
    const lockedRatio =
      typeof saved.lockedRatio === 'number' &&
      Number.isFinite(saved.lockedRatio) &&
      saved.lockedRatio > 0
        ? saved.lockedRatio
        : null
    return {
      ...base,
      ...saved,
      lockedRatio,
      params: {
        ...base.params,
        ...saved.params,
        components: { ...saved.params?.components },
      },
    }
  } catch {
    return base
  }
}

export function saveSessionState(state: SessionState): void {
  try {
    sessionStorage.setItem(STORAGE_KEY, JSON.stringify(state))
  } catch {
    // Ignore storage write errors (e.g. quota or privacy restrictions).
  }
}
