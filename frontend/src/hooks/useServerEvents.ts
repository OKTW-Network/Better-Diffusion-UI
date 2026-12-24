import { useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'
import { CLIENT_ID, type ImageMeta, type Job, type ModelEntry } from '@/api/client'
import { addImages, applyJobUpdate, isFinal, mergeJob, removeImage, replaceEntry, newJobImages, type JobUpdate, type ServerEvent } from '@/api/events'
import {
  CIVITAI_STATUS_KEY,
  DOWNLOADS_KEY,
  HEALTH_KEY,
  IMAGES_KEY,
  LIBRARY_KEY,
  MODELS_KEY,
  PROFILES_KEY,
  SETTINGS_KEY,
} from '@/api/queryKeys'

/** `connecting` also covers the first seconds of a reconnect; `offline` is a real outage. */
export type ConnectionStatus = 'connecting' | 'open' | 'offline'

export interface ServerEventHandlers {
  /** Every job message, for any tab's job. */
  onJob: (u: JobUpdate) => void
  /** Unfinished jobs on (re)connect; jobs that finished while disconnected are missing from it. */
  onSnapshot: (jobs: Job[]) => void
  onImageDeleted: (id: string) => void
  /** The job this tab follows, read on (re)connect: the server sends its previews also when another page load
   * of this tab submitted it. Jobs this page load submits get them anyway. */
  jobId: string | undefined
}

// a hidden tab lets go of its stream: HTTP/1.1 allows 6 connections per host across all tabs
const HIDDEN_GRACE_MS = 10_000
// the server pings every 5s; silence means a dead connection, e.g. after sleep or a network change. A server
// that shuts down or crashes closes the stream, which shows at once
const WATCHDOG_MS = 15_000
// the browser reconnects a dropped stream by itself after `retry: 2000` (e.g. the server dropped a slow tab, or a
// short network blip); only a longer outage shows as offline
const OFFLINE_GRACE_MS = 3000
const BACKOFF_MS = [1000, 2000, 5000]
const KNOWN_JOBS = 20
// what may have changed while no stream was open
const RESYNC_KEYS = [IMAGES_KEY, MODELS_KEY, LIBRARY_KEY, HEALTH_KEY, SETTINGS_KEY, PROFILES_KEY, CIVITAI_STATUS_KEY]

/** Keeps one /api/events stream open while the tab is visible and applies its messages to the query cache. */
export function useServerEvents(handlers: ServerEventHandlers) {
  const qc = useQueryClient()
  const [status, setStatus] = useState<ConnectionStatus>('connecting')
  const [activeJobIds, setActiveJobIds] = useState<string[]>([])
  const [clockOffset, setClockOffset] = useState(0)
  const handlersRef = useRef(handlers)
  // latest state of recent jobs, for a job whose messages arrive before the response that created it
  const known = useRef(new Map<string, Job>())
  useEffect(() => {
    handlersRef.current = handlers
  })

  useEffect(() => {
    let es: EventSource | null = null
    let stopped = false
    let opened = false
    let attempt = 0
    let retryTimer: number | undefined
    let watchdog: number | undefined
    let hideTimer: number | undefined
    let offlineTimer: number | undefined

    const clearOfflineTimer = () => {
      window.clearTimeout(offlineTimer)
      offlineTimer = undefined
    }

    const disconnect = () => {
      es?.close()
      es = null
      window.clearTimeout(watchdog)
      window.clearTimeout(retryTimer)
      clearOfflineTimer()
    }

    const remember = (u: JobUpdate) => {
      const merged = mergeJob(known.current.get(u.id), u)
      known.current.delete(u.id) // re-insert as the newest
      // a finished job's previews are never shown again
      known.current.set(u.id, isFinal(merged) ? { ...merged, previews: [] } : merged)
      if (known.current.size > KNOWN_JOBS) known.current.delete(known.current.keys().next().value as string)
    }

    const handle = (msg: ServerEvent) => {
      if ('origin' in msg && msg.origin === CLIENT_ID) return
      switch (msg.type) {
        case 'snapshot':
          if (typeof msg.now === 'number') setClockOffset(msg.now - Date.now() / 1000)
          setActiveJobIds(msg.jobs.map((j) => j.id))
          for (const j of msg.jobs) remember(j)
          qc.setQueryData(DOWNLOADS_KEY, msg.downloads)
          handlersRef.current.onSnapshot(msg.jobs)
          break
        case 'job': {
          const u = msg.job
          const added = newJobImages(known.current.get(u.id), u)
          setActiveJobIds((a) => applyJobUpdate(a, u))
          remember(u)
          if (added.length > 0) {
            qc.setQueryData<ImageMeta[]>(IMAGES_KEY, (list) => addImages(list, added))
          }
          if (u.status === 'done') {
            void qc.invalidateQueries({ queryKey: MODELS_KEY }) // the job may have downloaded default components
          }
          // a GPU picked in settings while the job ran shows its real Triton result only now (device_info)
          if (isFinal(u)) void qc.invalidateQueries({ queryKey: HEALTH_KEY })
          handlersRef.current.onJob(u)
          break
        }
        case 'downloads':
          qc.setQueryData(DOWNLOADS_KEY, msg.downloads)
          break
        case 'image_deleted':
          for (const [jobId, cached] of known.current) {
            const images = removeImage(cached.images, msg.id)
            if (images !== cached.images) known.current.set(jobId, { ...cached, images })
          }
          qc.setQueryData<ImageMeta[]>(IMAGES_KEY, (list) => removeImage(list, msg.id))
          handlersRef.current.onImageDeleted(msg.id)
          break
        case 'model_entry':
          qc.setQueryData<ModelEntry[]>(LIBRARY_KEY, (list) => replaceEntry(list, msg.entry))
          break
        case 'settings':
          qc.setQueryData(SETTINGS_KEY, msg.settings)
          break
        case 'invalidate':
          for (const key of msg.keys) void qc.invalidateQueries({ queryKey: [key] })
          break
        case 'shutdown': // no grace: the server is going away
          void retry()
          break
      }
    }

    const armWatchdog = () => {
      window.clearTimeout(watchdog)
      watchdog = window.setTimeout(() => {
        disconnect()
        setStatus('offline')
        connect()
      }, WATCHDOG_MS)
    }

    // the browser gives up on HTTP errors (401, or 5xx from the Vite proxy while the backend is down)
    const retry = async () => {
      disconnect()
      setStatus('offline')
      try {
        if ((await fetch('/api/health')).status === 401) {
          location.reload()
          return
        }
      } catch {
        // offline: try again below
      }
      if (stopped || es) return
      retryTimer = window.setTimeout(connect, BACKOFF_MS[Math.min(attempt, BACKOFF_MS.length - 1)])
      attempt += 1
    }

    function connect() {
      if (stopped || es || document.visibilityState === 'hidden') return
      window.clearTimeout(retryTimer)
      // EventSource cannot send headers; the browser's own reconnects keep this URL, which is fine: jobs this
      // page load submits reach it through `client`
      const params = new URLSearchParams({ client: CLIENT_ID })
      const jobId = handlersRef.current.jobId
      if (jobId) params.set('job', jobId)
      const source = new EventSource(`/api/events?${params}`)
      es = source
      armWatchdog()
      source.addEventListener('open', () => {
        attempt = 0
        clearOfflineTimer()
        setStatus('open')
        void qc.refetchQueries({ predicate: (q) => q.state.status === 'error' })
        if (opened) for (const key of RESYNC_KEYS) void qc.invalidateQueries({ queryKey: key })
        opened = true
      })
      source.addEventListener('message', (e) => {
        armWatchdog()
        handle(JSON.parse(e.data))
      })
      source.addEventListener('error', () => {
        if (source !== es) return
        if (source.readyState === EventSource.CLOSED) {
          void retry()
          return
        }
        // the browser reconnects by itself; no new jobs meanwhile, but the current one stays on screen
        setStatus((s) => (s === 'open' ? 'connecting' : s))
        if (offlineTimer === undefined) offlineTimer = window.setTimeout(() => setStatus('offline'), OFFLINE_GRACE_MS)
      })
    }

    const onVisibilityChange = () => {
      window.clearTimeout(hideTimer)
      if (document.visibilityState === 'hidden') hideTimer = window.setTimeout(disconnect, HIDDEN_GRACE_MS)
      else connect()
    }

    document.addEventListener('visibilitychange', onVisibilityChange)
    connect()
    return () => {
      stopped = true
      disconnect()
      window.clearTimeout(hideTimer)
      document.removeEventListener('visibilitychange', onVisibilityChange)
    }
  }, [qc])

  return {
    status,
    clockOffset,
    /** Unfinished jobs of every tab, in the order they run. */
    activeJobIds,
    /** The latest state of a recent job, if any message about it arrived. */
    knownJob: (id: string) => known.current.get(id),
  }
}
