import type { GenerateParams } from '@/api/client'
import type { PromptAssistSettings } from '@/lib/promptAssist'

export type PromptMode = 'collapsed' | 'default' | 'expanded'
export type SettingsTab = 'generation' | 'system'
export type GenerationSettings = Omit<GenerateParams, 'prompt' | 'negative_prompt'>

export interface FloatingPromptBarProps {
  prompt: string
  negativePrompt: string
  onPromptChange: (v: string) => void
  onNegativePromptChange: (v: string) => void
  negativeOffReason: string | null
  /** null when the architecture cannot parse A1111 prompt syntax */
  a1111Prompt: boolean | null
  onA1111PromptChange: (on: boolean) => void
  mode: PromptMode
  onModeChange: (m: PromptMode) => void
  showNegative: boolean
  onShowNegativeChange: (open: boolean) => void
  busy: boolean
  progress: number
  statusText: string | null
  statusDetail: string | null
  error: string | null
  onDismissError: () => void
  onGenerate: (assistSettings: PromptAssistSettings) => void
  /** No live connection to the server: generating is off. */
  disconnected: boolean
  submitting: boolean
  cancelling: boolean
  onCancel: () => void
  highlightField: string | null
}
