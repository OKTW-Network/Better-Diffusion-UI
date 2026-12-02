import type { GenerateParams } from '@/api/client'
import type { PromptMode, SettingsTab } from '@/types'

const STORAGE_KEY = 'better-diffusion-ui:session-state:v1'

interface SessionState {
  params: GenerateParams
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
    },
    promptMode: 'default',
    showNegative: false,
    settingsTab: 'generation',
  }
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY)
    if (!raw) return base
    const saved = JSON.parse(raw) as Partial<SessionState> | null
    if (!saved || typeof saved !== 'object' || Array.isArray(saved)) return base
    return {
      ...base,
      ...saved,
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
