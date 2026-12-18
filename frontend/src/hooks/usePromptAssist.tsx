import { useQuery } from '@tanstack/react-query'
import { useMemo, useRef, useState, type KeyboardEvent } from 'react'
import { getDanbooruTags } from '@/api/client'
import { DANBOORU_KEY } from '@/api/queryKeys'
import { SuggestionList } from '@/components/PromptAssist'
import {
  DANBOORU_CATEGORIES,
  TAG_CATEGORIES,
  applySuggestion,
  currentToken,
  loadPromptAssistSettings,
  savePromptAssistSettings,
  suggest,
  tidyPrompt,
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
export function usePromptAssist({ settings, danbooru }: AssistSettings, escapeBrackets: boolean) {
  const [open, setOpen] = useState<{
    el: HTMLTextAreaElement
    items: Suggestion[]
    index: number
  } | null>(null)

  const autoSpacedAt = useRef<number | null>(null)

  const insertTag = (el: HTMLTextAreaElement, start: number, end: number, text: string) => {
    insert(el, start, end, text)
    if (!settings.autoSpaceAfterComma || !/, ?$/.test(text)) return
    if (text.endsWith(',')) el.setSelectionRange(el.selectionStart + 1, el.selectionStart + 1)
    autoSpacedAt.current = el.selectionStart
  }

  const tidy = (el: HTMLTextAreaElement) => {
    const text = tidyPrompt(el.value, settings)
    if (text === el.value) return
    const caret = text.length - tidyPrompt(el.value.slice(el.selectionEnd), settings).length
    insert(el, 0, el.value.length, text)
    el.setSelectionRange(caret, caret)
    setOpen(null)
  }

  const update = (el: HTMLTextAreaElement) => {
    if (el.selectionStart !== el.selectionEnd) return setOpen(null)
    const items = suggest(currentToken(el.value, el.selectionStart).query, settings, danbooru)
    setOpen(items.length ? { el, items, index: 0 } : null)
  }

  const accept = (tag: Suggestion) => {
    if (!open) return
    const { el } = open
    const r = applySuggestion(el.value, el.selectionStart, tag, settings.autoSpaceAfterComma, escapeBrackets)
    insertTag(el, r.start, r.end, r.insert)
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
      insertTag(el, selectionStart, selectionEnd, el.value[selectionEnd] === ' ' ? ',' : ', ')
      return true
    }
    if (e.key === ' ' && plain) {
      const { selectionStart, selectionEnd, value } = e.currentTarget
      const atAutoSpace = selectionStart === autoSpacedAt.current && value[selectionStart - 1] === ' '
      if (selectionStart === selectionEnd && atAutoSpace) {
        e.preventDefault()
        autoSpacedAt.current = null
        return true
      }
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
    tidy,
    textareaProps: {
      onInput: (e: { currentTarget: HTMLTextAreaElement }) => {
        autoSpacedAt.current = null
        update(e.currentTarget)
      },
      onBlur: () => setOpen(null),
      onClick: () => setOpen(null),
    },
  }
}
