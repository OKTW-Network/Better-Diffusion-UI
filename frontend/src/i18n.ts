import i18n, { type BackendModule } from 'i18next'
import LanguageDetector from 'i18next-browser-languagedetector'
import { initReactI18next } from 'react-i18next'
import type { Job, TimingKey } from '@/api/client'
import { formatBytes } from '@/lib/utils'
import en, { type Locale } from '@/locales/en'

declare module 'i18next' {
  interface CustomTypeOptions {
    resources: { translation: typeof en }
  }
}

export const LANGUAGES = [
  { value: 'en', label: 'English' },
  { value: 'zh-TW', label: '繁體中文' },
  { value: 'zh-CN', label: '简体中文' },
  { value: 'ja', label: '日本語' },
]

const LOCALE_LOADERS: Record<string, () => Promise<{ default: Locale }>> = {
  'zh-TW': () => import('@/locales/zh-TW'),
  'zh-CN': () => import('@/locales/zh-CN'),
  ja: () => import('@/locales/ja'),
}

const localeBackend: BackendModule = {
  type: 'backend',
  callbackApi: false,
  init() {},
  read(language) {
    const loader = LOCALE_LOADERS[language]
    if (!loader) return false
    return loader().then((mod) => mod.default)
  },
}

i18n.on('languageChanged', (lng) => {
  document.documentElement.lang = lng
})

await i18n
  .use(localeBackend)
  .use(LanguageDetector)
  .use(initReactI18next)
  .init({
    resources: {
      en: { translation: en },
    },
    partialBundledLanguages: true,
    supportedLngs: LANGUAGES.map((l) => l.value),
    fallbackLng: 'en',
    interpolation: { escapeValue: false },
    detection: {
      order: ['localStorage', 'navigator'],
      lookupLocalStorage: 'better-diffusion-ui:language',
      caches: ['localStorage'],
      convertDetectedLanguage: (lng) => {
        const l = lng.toLowerCase()
        if (!l.startsWith('zh')) return lng
        return /hant|tw|hk|mo/.test(l) ? 'zh-TW' : 'zh-CN'
      },
    },
  })

type Phase = NonNullable<Job['phase']>
type PhaseArgs = NonNullable<Job['phase_args']>
type Stage = NonNullable<Job['stage']>
type Activity = NonNullable<Job['activity']>
type ActivityArgs = NonNullable<Job['activity_args']>

const STAGE_KEYS: Record<Stage, keyof Locale> = {
  queued: 'queued',
  downloading: 'stageDownloading',
  loading: 'stageLoading',
  encoding: 'stageEncoding',
  generating: 'stageGenerating',
  finishing: 'stageFinishing',
}

export const OVERHEAD_LABELS = [
  ['compile', 'profileFieldTorchCompile'],
  ['tunable_op', 'profileFieldTunableOp'],
  ['offload', 'cpuOffload'],
] as const satisfies readonly (readonly [TimingKey, keyof Locale])[]

/** Localized label for a macro job stage (or "Starting" before the worker enters one). */
export function stageLabel(stage: Job['stage'] | undefined): string {
  return stage ? i18n.t(STAGE_KEYS[stage]) : i18n.t('starting')
}

const COMPONENT_LABELS: Record<string, string> = {
  checkpoint: 'Checkpoint',
  unet: 'UNet',
  dit: 'DiT',
  te: 'TE',
  te1: 'TE1',
  te2: 'TE2',
  vae: 'VAE',
}

const component = (a: PhaseArgs) =>
  (typeof a.component === 'string' && COMPONENT_LABELS[a.component]) || i18n.t('model')

const PHASES: Record<Phase, (a: PhaseArgs, progress: Job['progress']) => [string, string | null]> = {
  downloading: (a) => {
    let detail: string | null = null
    if (typeof a.done === 'number') {
      detail = formatBytes(a.done)
      if (Number(a.total) > 0) detail += `/${formatBytes(Number(a.total))}`
    }
    const name = component(a)
    const text = Number(a.count) > 1 ? `${a.index}/${a.count} ${name}` : name
    return [text, detail]
  },
  downloading_tokenizer: () => [i18n.t('statusDownloadingTokenizer'), null],
  loading_model: (a, progress) => [
    i18n.t('statusLoading', { name: component(a) }),
    progress == null ? null : `${Math.round(progress * 100)}%`,
  ],
  converting_weights: (a, progress) => [
    i18n.t('statusConverting', { name: component(a) }),
    progress == null ? null : `${Math.round(progress * 100)}%`,
  ],
  moving_to_gpu: () => [i18n.t('statusMovingToGpu'), null],
  applying_loras: () => [i18n.t('statusApplyingLoras'), null],
  setting_up_offload: () => [i18n.t('statusSettingUpOffload'), null],
  loading_preview_decoder: () => [i18n.t('statusPreviewDecoder'), null],
  encoding_prompt: () => [i18n.t('statusEncodingPrompt'), null],
  preparing: () => [i18n.t('statusPreparing'), null],
  compiling: (a) => [i18n.t('statusCompiling'), i18n.t('statusGraphs', { count: Number(a.graphs) })],
  tuning: (a) => [
    i18n.t('statusTuning'),
    Number(a.tuned) > 0 ? i18n.t('statusTuned', { n: a.tuned }) : null,
  ],
  decoding: () => [i18n.t('statusDecoding'), null],
  saving: () => [i18n.t('statusSaving'), null],
}

const COMPACT_ACTIVITIES: Record<Activity, (a: ActivityArgs) => string> = {
  compiling: (a) => i18n.t('activityCompiling', { count: Number(a.graphs) }),
  tuning: (a) =>
    Number(a.tuned) > 0
      ? i18n.t('activityTuning', { n: a.tuned })
      : i18n.t('activityTuningActive'),
}

/** Localized [text, detail] for the job's current non-step phase, or null outside one. */
export function phaseText(job: Job): [string, string | null] | null {
  return job.phase ? PHASES[job.phase](job.phase_args ?? {}, job.progress) : null
}

/** Localized [text, detail] for a background optimization activity when shown as the primary status. */
export function activityText(job: Job): [string, string | null] | null {
  return job.activity ? PHASES[job.activity](job.activity_args ?? {}, null) : null
}

/** Compact localized label for a background optimization activity when shown inline as a suffix. */
export function activityCompact(job: Job): string | null {
  return job.activity ? COMPACT_ACTIVITIES[job.activity](job.activity_args ?? {}) : null
}

export default i18n
