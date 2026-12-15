import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'
import { getDownloads, identifyModel, type ModelDownload, type ModelEntry } from '@/api/client'
import { replaceEntry } from '@/api/events'

export const LIBRARY_KEY = ['model-library']
export const DOWNLOADS_KEY = ['civitai-downloads']
const EMPTY_DOWNLOADS: ModelDownload[] = []

export const entryKey = (e: Pick<ModelEntry, 'folder' | 'name'>) => `${e.folder}/${e.name}`

/** Download progress arrives over /api/events, which also refreshes the model lists when one finishes. */
export function useDownloads() {
  const query = useQuery({ queryKey: DOWNLOADS_KEY, queryFn: getDownloads, staleTime: Infinity })
  return query.data ?? EMPTY_DOWNLOADS
}

export type IdentifyAll = ReturnType<typeof useIdentifyAll>

/** Identifies every model not yet matched to Civitai; lives in App so a run survives switching sidebar sections. */
export function useIdentifyAll() {
  const qc = useQueryClient()
  const [progress, setProgress] = useState<{ done: number; total: number } | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [notFound, setNotFound] = useState(0)

  async function run(entries: ModelEntry[]) {
    const todo = entries.filter((e) => !e.meta.civitai)
    setError(null)
    setNotFound(0)
    setProgress({ done: 0, total: todo.length })
    for (const [i, e] of todo.entries()) {
      let r: Awaited<ReturnType<typeof identifyModel>>
      try {
        // oxlint-disable-next-line no-await-in-loop -- one at a time: each call hashes a multi-GB file
        r = await identifyModel(e)
      } catch (err) {
        setError(String(err))
        break
      }
      qc.setQueryData<ModelEntry[]>(LIBRARY_KEY, (list) => replaceEntry(list, r.entry))
      if (!r.found) setNotFound((n) => n + 1)
      setProgress({ done: i + 1, total: todo.length })
    }
    setProgress(null)
  }

  return { progress, error, notFound, run }
}
