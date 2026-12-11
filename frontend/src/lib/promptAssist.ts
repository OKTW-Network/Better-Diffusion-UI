// Danbooru tag categories, plus 'quality' for the built-in list
export const TAG_CATEGORIES = ['quality', 'general', 'artist', 'copyright', 'character', 'meta'] as const
export type TagCategory = (typeof TAG_CATEGORIES)[number]
export const DANBOORU_CATEGORIES: Record<number, TagCategory> = {
  0: 'general',
  1: 'artist',
  3: 'copyright',
  4: 'character',
  5: 'meta',
}

export const DANBOORU_KEY = ['danbooru-tags']

export interface PromptAssistSettings {
  sources: Record<TagCategory, boolean>
  autoSpaceAfterComma: boolean
}

export interface Suggestion {
  name: string
  category: TagCategory
  count?: number
}

const QUALITY_TAGS = [
  'masterpiece',
  'best quality',
  'amazing quality',
  'great quality',
  'high quality',
  'good quality',
  'normal quality',
  'low quality',
  'bad quality',
  'worst quality',
  'very aesthetic',
  'aesthetic',
  'displeasing',
  'very displeasing',
  'absurdres',
  'highres',
  'lowres',
  'newest',
  'recent',
  'mid',
  'early',
  'old',
  'safe',
  'sensitive',
  'nsfw',
  'explicit',
  ...[9, 8, 7, 6, 5, 4].flatMap((n) => [`score_${n}`, `score_${n}_up`]),
].map((name): Suggestion => ({ name, category: 'quality' }))

const STORAGE_KEY = 'better-diffusion-ui:prompt-assist:v1'
const DEFAULTS: PromptAssistSettings = {
  sources: Object.fromEntries(TAG_CATEGORIES.map((c) => [c, true])) as Record<TagCategory, boolean>,
  autoSpaceAfterComma: true,
}

export function loadPromptAssistSettings(): PromptAssistSettings {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '{}') as Partial<PromptAssistSettings>
    return { ...DEFAULTS, ...saved, sources: { ...DEFAULTS.sources, ...saved.sources } }
  } catch {
    return DEFAULTS
  }
}

export function savePromptAssistSettings(s: PromptAssistSettings): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(s))
  } catch {
    // Ignore storage write errors (e.g. quota or privacy restrictions).
  }
}

/** The tag around `cursor`, between commas / newlines; `query` is the part before the cursor. */
export function currentToken(text: string, cursor: number): { start: number; end: number; query: string } {
  const before = text.slice(0, cursor)
  const sep = Math.max(before.lastIndexOf(','), before.lastIndexOf('\n'))
  const typed = before.slice(sep + 1)
  const start = cursor - typed.trimStart().length
  const end = cursor + /^[^,\n]*/.exec(text.slice(cursor))![0].trimEnd().length
  return { start, end, query: text.slice(start, cursor) }
}

const normalize = (s: string) => s.toLowerCase().replaceAll(' ', '_')
const QUALITY_NORMALIZED = QUALITY_TAGS.map((t) => normalize(t.name))
const QUALITY_NAMES = new Set(QUALITY_NORMALIZED)
const normalizedCache = new WeakMap<Suggestion[], string[]>()

function getNormalizedNames(list: Suggestion[]): string[] {
  let cached = normalizedCache.get(list)
  if (!cached) {
    cached = list.map((t) => normalize(t.name))
    normalizedCache.set(list, cached)
  }
  return cached
}

/** Prefix matches first, then substring matches; `danbooru` is expected sorted by post count. */
export function suggest(
  query: string,
  settings: PromptAssistSettings,
  danbooru: Suggestion[],
  limit = 10,
): Suggestion[] {
  if (limit <= 0) return []
  const q = normalize(query.trim())
  if (!q) return []
  const prefix: Suggestion[] = []
  const contains: Suggestion[] = []

  if (settings.sources.quality) {
    for (let idx = 0; idx < QUALITY_TAGS.length; idx++) {
      const i = QUALITY_NORMALIZED[idx].indexOf(q)
      if (i === 0) {
        prefix.push(QUALITY_TAGS[idx])
        if (prefix.length >= limit) return prefix
      } else if (i > 0 && contains.length < limit - prefix.length) {
        contains.push(QUALITY_TAGS[idx])
      }
    }
  }

  if (danbooru.length > 0) {
    const normNames = getNormalizedNames(danbooru)
    const checkQualityDup = settings.sources.quality
    for (let idx = 0; idx < danbooru.length; idx++) {
      const t = danbooru[idx]
      if (!settings.sources[t.category]) continue
      const norm = normNames[idx]
      const i = norm.indexOf(q)
      if (i < 0) continue
      if (checkQualityDup && QUALITY_NAMES.has(norm)) continue
      if (i === 0) {
        prefix.push(t)
        if (prefix.length >= limit) return prefix
      } else if (contains.length < limit - prefix.length) {
        contains.push(t)
      }
    }
  }

  return [...prefix, ...contains].slice(0, limit)
}

// shortcut: emoticon tags like ^_^ also lose their underscore; add an exception list if users hit it
export const tagText = (t: Suggestion) => (t.category === 'quality' ? t.name : t.name.replaceAll('_', ' '))

/** Text and caret after accepting `tag` for the token at `cursor`; adds a comma unless one already follows. */
export function applySuggestion(
  text: string,
  cursor: number,
  tag: Suggestion,
  autoSpace: boolean,
): { start: number; end: number; insert: string } {
  const { start, end } = currentToken(text, cursor)
  let suffix = autoSpace ? ', ' : ','
  if (/^\s*,/.test(text.slice(end))) suffix = ''
  return { start, end, insert: tagText(tag) + suffix }
}
