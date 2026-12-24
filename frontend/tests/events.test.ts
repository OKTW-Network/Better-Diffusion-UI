import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import type { ImageMeta, Job } from '../src/api/client.ts'
import {
  addImages,
  applyJobUpdate,
  jobsAhead,
  lastRoundImages,
  mergeJob,
  newJobImages,
  removeImage,
  type JobUpdate,
} from '../src/api/events.ts'

const job = (id: string, fields: Partial<Job> = {}) =>
  ({ id, status: 'queued', step: 0, previews: [], images: [], ...fields }) as Job
const update = (id: string, fields: Partial<JobUpdate> = {}) => {
  const { previews: _, images: __, ...rest } = job(id)
  return { ...rest, ...fields } as JobUpdate
}

describe('job updates', () => {
  it('keeps the shown previews and images when a message omits them, and takes updated ones', () => {
    const img1 = { id: '20260101-000000-0001' } as ImageMeta
    const img2 = { id: '20260101-000000-0002' } as ImageMeta
    const cur = job('a', { status: 'running', previews: ['data:a1', 'data:a2'], images: [img1] })
    const stepOnly = mergeJob(cur, update('a', { status: 'running', step: 2 }))
    assert.deepEqual(stepOnly.previews, ['data:a1', 'data:a2'])
    assert.deepEqual(stepOnly.images, [img1])
    assert.deepEqual(newJobImages(cur, update('a', { status: 'running', step: 2 })), [])
    assert.deepEqual(newJobImages(cur, update('a', { images: [img1, img2] })), [img2])
    assert.deepEqual(mergeJob(cur, update('a', { status: 'done', previews: [], images: [img2] })).previews, [])
    assert.deepEqual(mergeJob(cur, update('a', { status: 'done', images: [img2] })).images, [img2])
  })

  it('lists unfinished jobs in submission order and drops finished ones', () => {
    let active: string[] = []
    active = applyJobUpdate(active, update('a', { status: 'running' }))
    active = applyJobUpdate(active, update('b'))
    const listed = active
    // progress keeps the same array, so it does not re-render
    assert.equal(applyJobUpdate(active, update('a', { status: 'running', step: 3 })), listed)
    assert.deepEqual(active, ['a', 'b'])
    active = applyJobUpdate(active, update('a', { status: 'done' }))
    assert.deepEqual(active, ['b'])
    assert.equal(applyJobUpdate(active, update('z', { status: 'cancelled' })), active)
  })

  it('counts the jobs that run first', () => {
    const active = ['a', 'b', 'c']
    assert.equal(jobsAhead(active, 'a'), 0)
    assert.equal(jobsAhead(active, 'c'), 2)
    assert.equal(jobsAhead(active, 'mine'), 3) // its own message has not arrived yet
  })
})

const image = (id: string) => ({ id }) as ImageMeta
const withPos = (id: string, batch_pos: number) => ({ id, batch_pos }) as ImageMeta

describe('gallery cache', () => {
  const list = [image('20260102-000000-bbbb'), image('20260101-000000-aaaa')]

  it('removes a deleted image', () => {
    assert.deepEqual(removeImage(list, '20260101-000000-aaaa')?.map((m) => m.id), ['20260102-000000-bbbb'])
    assert.equal(removeImage(list, 'missing'), list)
  })

  it('inserts batches newest first without duplicates and picks the latest round', () => {
    const m1 = image('20260103-000000-0001')
    const m2 = image('20260104-000000-0002')
    const merged = addImages(list, [m2, m1, m2, list[0]])
    assert.deepEqual(merged?.map((m) => m.id), [
      '20260104-000000-0002',
      '20260103-000000-0001',
      '20260102-000000-bbbb',
      '20260101-000000-aaaa',
    ])
    assert.equal(addImages(merged, [m1]), merged)
    assert.deepEqual(addImages(list, [image('20251231-000000-dddd')])?.at(-1)?.id, '20251231-000000-dddd')
    assert.equal(addImages(undefined, [image('x')]), undefined) // not loaded yet: the first fetch includes it

    const sequential = [withPos('a', 0), withPos('b', 1), withPos('c', 2)]
    assert.deepEqual(lastRoundImages(sequential, 1).map((m) => m.id), ['c'])
    const round3 = [
      withPos('a', 0), withPos('b', 1), withPos('c', 2), withPos('d', 3),
      withPos('e', 4), withPos('f', 5),
    ]
    assert.deepEqual(lastRoundImages(round3, 4).map((m) => m.id), ['e', 'f'])
    // deleted item in the last round keeps only the remaining items of that round
    assert.deepEqual(lastRoundImages([withPos('a', 0), withPos('c', 2), withPos('d', 3)], 2).map((m) => m.id), ['c', 'd'])
    assert.deepEqual(lastRoundImages([], 4), [])
  })
})
