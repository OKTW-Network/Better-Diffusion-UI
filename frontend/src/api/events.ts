// Messages of the /api/events stream and the pure state updates they drive
import type { ImageMeta, Job, ModelDownload, ModelEntry, SystemSettings } from './client'

/** A `job` message omits `previews` and `images` when unchanged since the last one. */
export type JobUpdate = Omit<Job, 'previews' | 'images'> & {
  previews?: Job['previews']
  images?: Job['images']
}

/** `origin` names the tab whose request caused the message; that tab has applied the change already. */
type Posted<T> = T & { origin?: string }

export type ServerEvent =
  | { type: 'snapshot'; jobs: Job[]; downloads: ModelDownload[]; now?: number }
  | { type: 'job'; job: JobUpdate }
  | { type: 'downloads'; downloads: ModelDownload[] }
  | Posted<{ type: 'image_deleted'; id: string }>
  | Posted<{ type: 'model_entry'; entry: ModelEntry }>
  | Posted<{ type: 'settings'; settings: SystemSettings }>
  | Posted<{ type: 'invalidate'; keys: string[] }>
  | { type: 'ping' }
  | { type: 'shutdown' }

const FINAL_STATUSES = new Set<Job['status']>(['done', 'error', 'cancelled'])
export const isFinal = (j: Pick<Job, 'status'>) => FINAL_STATUSES.has(j.status)

/** Merge an update into a job, keeping previous previews and images when the update omits them. */
export const mergeJob = (cur: Job | undefined, u: JobUpdate): Job =>
  ({
    ...cur,
    ...u,
    previews: 'previews' in u ? (u.previews ?? []) : (cur?.previews ?? []),
    images: 'images' in u ? (u.images ?? []) : (cur?.images ?? []),
  }) as Job

/** Images present in `u` that were not in `prev.images`. */
export function newJobImages(prev: Job | undefined, u: JobUpdate): ImageMeta[] {
  if (!u.images || u.images.length === 0) return []
  const prevImages = prev?.images
  if (!prevImages || prevImages.length === 0) return u.images
  const seen = new Set(prevImages.map((m) => m.id))
  return u.images.filter((m) => !seen.has(m.id))
}

/** Images belonging to the latest completed round (at most `batchSize`). */
export function lastRoundImages(images: ImageMeta[], batchSize: number): ImageMeta[] {
  const last = images.at(-1)
  if (!last) return []
  if (batchSize <= 1) return [last]
  const lastRound = Math.floor((last.batch_pos ?? images.length - 1) / batchSize)
  return images.filter((m, i) => Math.floor((m.batch_pos ?? i) / batchSize) === lastRound)
}

/** Ids of unfinished jobs in submission order; the same array unless a job is added or finishes, so progress
 * messages do not re-render. */
export function applyJobUpdate(active: string[], u: Pick<Job, 'id' | 'status'>): string[] {
  const listed = active.includes(u.id)
  if (isFinal(u)) return listed ? active.filter((id) => id !== u.id) : active
  return listed ? active : [...active, u.id]
}

/** Jobs that run before `id`: the ones submitted earlier, or all others while `id` is not listed yet. */
export function jobsAhead(active: string[], id: string): number {
  const idx = active.indexOf(id)
  return idx < 0 ? active.length : idx
}

/** Insert multiple images newest-first in one pass, skipping duplicates. */
export function addImages(list: ImageMeta[] | undefined, images: ImageMeta[]): ImageMeta[] | undefined {
  if (!list || images.length === 0) return list
  const existing = new Set(list.map((m) => m.id))
  const toAdd = images.filter((m) => {
    if (existing.has(m.id)) return false
    existing.add(m.id)
    return true
  })
  if (toAdd.length === 0) return list
  return [...list, ...toAdd].toSorted((a, b) => {
    if (a.id < b.id) return 1
    if (a.id > b.id) return -1
    return 0
  })
}

export const removeImage = (list: ImageMeta[] | undefined, id: string) =>
  list?.some((m) => m.id === id) ? list.filter((m) => m.id !== id) : list

/** Swap in a changed library entry; one not listed yet arrives with the next full fetch. */
export const replaceEntry = (list: ModelEntry[] | undefined, entry: ModelEntry) =>
  list?.map((e) => (e.folder === entry.folder && e.name === entry.name ? entry : e))
