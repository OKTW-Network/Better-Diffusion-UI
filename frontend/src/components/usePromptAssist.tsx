import { useQuery } from '@tanstack/react-query'
import { useMemo, useState, type KeyboardEvent } from 'react'
import { getDanbooruTags } from '@/api/client'
import { SuggestionList } from '@/components/PromptAssist'
import {
  DANBOORU_CATEGORIES,
  DANBOORU_KEY,
  TAG_CATEGORIES,
  applySuggestion,
  currentToken,
  loadPromptAssistSettings,
  savePromptAssistSettings,
  suggest,
  type PromptAssistSettings,
  type Suggestion,
} from '@/lib/promptAssist'

/** Settings (persisted in localStorage) and the Danbooru tag list, loaded only while a Danbooru category is on. */
export function usePromptAssistSettings() {
  const [settings, setSettingsState] = useState(loadPromptAssistSettings)
  const setSettings = (s: PromptAssistSettings) => {
    setSettingsState(s)
    savePromptAssistSettings(s)
  }
  const query = useQuery({
    queryKey: DANBOORU_KEY,
    queryFn: getDanbooruTags,
    enabled: TAG_CATEGORIES.some((c) => c !== 'quality' && settings.sources[c]),
    staleTime: Infinity,
    retry: false,
  })
  const danbooru = useMemo(
    () =>
      (query.data?.tags ?? []).flatMap(([name, cat, count]): Suggestion[] => {
        const category = DANBOORU_CATEGORIES[cat]
        return category ? [{ name, category, count }] : []
      }),
    [query.data],
  )
  return { settings, setSettings, danbooru, danbooruQuery: query }
}

export type AssistSettings = ReturnType<typeof usePromptAssistSettings>
export type PromptAssist = ReturnType<typeof usePromptAssist>

// execCommand keeps the edit on the browser's undo stack and fires the normal change event
function insert(el: HTMLTextAreaElement, start: number, end: number, text: string) {
  el.setSelectionRange(start, end)
  document.execCommand('insertText', false, text)
}

/** Autocomplete and comma spacing for one textarea; spread `textareaProps` on it and render `popup` near it. */
export function usePromptAssist({ settings, danbooru }: AssistSettings) {
  const [open, setOpen] = useState<{
    el: HTMLTextAreaElement
    items: Suggestion[]
    index: number
  } | null>(null)

  const update = (el: HTMLTextAreaElement) => {
    if (el.selectionStart !== el.selectionEnd) return setOpen(null)
    const items = suggest(currentToken(el.value, el.selectionStart).query, settings, danbooru)
    setOpen(items.length ? { el, items, index: 0 } : null)
  }

  const accept = (tag: Suggestion) => {
    if (!open) return
    const { el } = open
    const r = applySuggestion(el.value, el.selectionStart, tag, settings.autoSpaceAfterComma)
    insert(el, r.start, r.end, r.insert)
    setOpen(null)
  }

  /** Returns true when the key was consumed. */
  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>): boolean => {
    if (e.nativeEvent.isComposing) return false
    const plain = !e.ctrlKey && !e.metaKey && !e.altKey
    if (open && plain) {
      const n = open.items.length
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        e.preventDefault()
        setOpen({ ...open, index: (open.index + (e.key === 'ArrowDown' ? 1 : n - 1)) % n })
        return true
      }
      if ((e.key === 'Enter' || e.key === 'Tab') && !e.shiftKey) {
        e.preventDefault()
        accept(open.items[open.index])
        return true
      }
      if (e.key === 'Escape') {
        e.preventDefault()
        setOpen(null)
        return true
      }
      if (['ArrowLeft', 'ArrowRight', 'Home', 'End', 'PageUp', 'PageDown'].includes(e.key)) setOpen(null)
    }
    if (e.key === ',' && plain && settings.autoSpaceAfterComma) {
      e.preventDefault()
      const el = e.currentTarget
      const { selectionStart, selectionEnd } = el
      insert(el, selectionStart, selectionEnd, el.value[selectionEnd] === ' ' ? ',' : ', ')
      return true
    }
    return false
  }

  const popup = open && (
    <SuggestionList
      items={open.items}
      index={open.index}
      onPick={accept}
      onHover={(index) => setOpen({ ...open, index })}
    />
  )

  return {
    popup,
    onKeyDown,
    textareaProps: {
      onInput: (e: { currentTarget: HTMLTextAreaElement }) => update(e.currentTarget),
      onBlur: () => setOpen(null),
      onClick: () => setOpen(null),
    },
  }
}
