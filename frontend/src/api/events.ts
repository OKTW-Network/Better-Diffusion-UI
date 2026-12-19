// Messages of the /api/events stream and the pure state updates they drive
import type { ImageMeta, Job, ModelDownload, ModelEntry, SystemSettings } from './client'

/** A `job` message omits `preview` when it is unchanged since the last one. */
export type JobUpdate = Omit<Job, 'preview'> & { preview?: Job['preview'] }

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

/** Merge an update into a job, keeping the previous preview when the update omits it. */
export const mergeJob = (cur: Job | undefined, u: JobUpdate): Job =>
  ({ ...cur, ...u, preview: 'preview' in u ? (u.preview ?? null) : (cur?.preview ?? null) }) as Job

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

/** Newest first, like the server's listing; ids are timestamps. */
export function addImage(list: ImageMeta[] | undefined, image: ImageMeta): ImageMeta[] | undefined {
  if (!list || list.some((m) => m.id === image.id)) return list
  const idx = list.findIndex((m) => m.id < image.id)
  return idx < 0 ? [...list, image] : [...list.slice(0, idx), image, ...list.slice(idx)]
}

export const removeImage = (list: ImageMeta[] | undefined, id: string) =>
  list?.some((m) => m.id === id) ? list.filter((m) => m.id !== id) : list

/** Swap in a changed library entry; one not listed yet arrives with the next full fetch. */
export const replaceEntry = (list: ModelEntry[] | undefined, entry: ModelEntry) =>
  list?.map((e) => (e.folder === entry.folder && e.name === entry.name ? entry : e))
