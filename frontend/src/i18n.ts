import i18n, { type BackendModule } from 'i18next'
import LanguageDetector from 'i18next-browser-languagedetector'
import { initReactI18next } from 'react-i18next'
import type { Job } from '@/api/client'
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

export const formatBytes = (n: number) =>
  n >= 2 ** 30 ? `${(n / 2 ** 30).toFixed(2)} GB` : `${(n / 2 ** 20).toFixed(0)} MB`

const OFFLOAD_KEYS = {
  model: 'offloadModel',
  group: 'offloadGroup',
  sequential: 'offloadSequential',
} as const

const COMPILE_LABELS: Record<string, string> = {
  compile: 'torch.compile',
  quant_matmul: 'torch.compile, INT8 / FP8 Matmul',
}

const paren = (text: string) => i18n.t('paren', { text })

const PHASES: Record<Phase, (a: PhaseArgs) => [string, string | null]> = {
  downloading: (a) => {
    let detail: string | null = null
    if (typeof a.done === 'number') {
      detail = formatBytes(a.done)
      if (Number(a.total) > 0) detail += ` / ${formatBytes(Number(a.total))}`
    }
    return [i18n.t('statusDownloading', { name: a.name }), detail]
  },
  downloading_tokenizer: (a) => [i18n.t('statusDownloadingTokenizer', { name: a.name }), null],
  loading_model: (a) => {
    const offload = OFFLOAD_KEYS[a.offload as keyof typeof OFFLOAD_KEYS]
    const compile = COMPILE_LABELS[String(a.compile)]
    const suffix = (offload ? paren(i18n.t(offload)) : '') + (compile ? paren(compile) : '')
    return [i18n.t('statusLoading', { name: a.name }) + suffix, null]
  },
  loading_preview_decoder: () => [i18n.t('statusPreviewDecoder'), null],
  preparing: () => [i18n.t('statusPreparing'), null],
  compiling: (a) => [i18n.t('statusCompiling'), i18n.t('statusGraphs', { count: Number(a.graphs) })],
  tuning: (a) => [i18n.t('statusTuning'), i18n.t('statusTuned', { n: a.tuned })],
  decoding: () => [i18n.t('statusDecoding'), null],
  saving: () => [i18n.t('statusSaving'), null],
}

/** Localized [text, detail] for the job's current non-step phase, or null outside one. */
export function phaseText(job: Job): [string, string | null] | null {
  return job.phase ? PHASES[job.phase](job.phase_args ?? {}) : null
}

export default i18n
