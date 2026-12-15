import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import type { ImageMeta, Job } from '../src/api/client.ts'
import { addImage, applyJobUpdate, jobsAhead, mergeJob, removeImage, type JobUpdate } from '../src/api/events.ts'

const job = (id: string, fields: Partial<Job> = {}) => ({ id, status: 'queued', step: 0, preview: null, ...fields }) as Job
const update = (id: string, fields: Partial<JobUpdate> = {}) => {
  const { preview: _, ...rest } = job(id)
  return { ...rest, ...fields } as JobUpdate
}

describe('job updates', () => {
  it('keeps the shown preview when a message omits it, and takes a cleared one', () => {
    const cur = job('a', { status: 'running', preview: 'data:a' })
    assert.equal(mergeJob(cur, update('a', { status: 'running', step: 2 })).preview, 'data:a')
    assert.equal(mergeJob(cur, update('a', { status: 'done', preview: null })).preview, null)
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

describe('gallery cache', () => {
  const list = [image('20260102-000000-bbbb'), image('20260101-000000-aaaa')]

  it('inserts a new image newest first, once', () => {
    const added = addImage(list, image('20260103-000000-cccc'))
    assert.deepEqual(added?.map((m) => m.id.slice(0, 8)), ['20260103', '20260102', '20260101'])
    assert.equal(addImage(added, image('20260103-000000-cccc')), added)
    assert.deepEqual(addImage(list, image('20251231-000000-dddd'))?.at(-1)?.id, '20251231-000000-dddd')
    assert.equal(addImage(undefined, image('x')), undefined) // not loaded yet: the first fetch includes it
  })

  it('removes a deleted image', () => {
    assert.deepEqual(removeImage(list, '20260101-000000-aaaa')?.map((m) => m.id), ['20260102-000000-bbbb'])
    assert.equal(removeImage(list, 'missing'), list)
  })
})
