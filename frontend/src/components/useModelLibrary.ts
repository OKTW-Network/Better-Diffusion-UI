import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'
import { getDownloads, identifyModel, type ModelDownload, type ModelEntry } from '@/api/client'

export const LIBRARY_KEY = ['model-library']
export const DOWNLOADS_KEY = ['civitai-downloads']
const EMPTY_DOWNLOADS: ModelDownload[] = []

export const entryKey = (e: Pick<ModelEntry, 'folder' | 'name'>) => `${e.folder}/${e.name}`

/** Polls while a download runs; refreshes the model lists when one finishes. */
export function useDownloads() {
  const qc = useQueryClient()
  const finished = useRef<Set<string> | null>(null)
  const query = useQuery({
    queryKey: DOWNLOADS_KEY,
    queryFn: getDownloads,
    refetchInterval: (q) => (q.state.data?.some((d) => d.status === 'queued' || d.status === 'running') ? 1000 : false),
  })
  useEffect(() => {
    if (!query.data) return
    const done = new Set(query.data.filter((d) => d.status === 'done').map((d) => d.id))
    if (finished.current && [...done].some((id) => !finished.current?.has(id))) {
      void qc.invalidateQueries({ queryKey: LIBRARY_KEY })
      void qc.invalidateQueries({ queryKey: ['models'] })
    }
    finished.current = done
  }, [query.data, qc])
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
      qc.setQueryData<ModelEntry[]>(LIBRARY_KEY, (list) =>
        list?.map((x) => (entryKey(x) === entryKey(r.entry) ? r.entry : x)),
      )
      if (!r.found) setNotFound((n) => n + 1)
      setProgress({ done: i + 1, total: todo.length })
    }
    setProgress(null)
  }

  return { progress, error, notFound, run }
}
