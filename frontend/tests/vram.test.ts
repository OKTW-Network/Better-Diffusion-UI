import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import type { GpuInfo, VramEstimate } from '../src/api/client.ts'
import { pickGpu, shouldShowVramPreview } from '../src/lib/vram.ts'

const GB = 2 ** 30

const est = (overrides: Partial<VramEstimate> = {}): VramEstimate => ({
  encoding: 2 * GB,
  generating: 6 * GB,
  finishing: 3 * GB,
  ram: 8 * GB,
  ram_total: 32 * GB,
  ...overrides,
})

describe('pickGpu', () => {
  const gpus: GpuInfo[] = [
    { index: 0, name: 'Integrated', memory: 16 * GB, integrated: true },
    { index: 1, name: 'Discrete 8G', memory: 8 * GB, integrated: false },
    { index: 2, name: 'Discrete 24G', memory: 24 * GB, integrated: false },
  ]

  it('picks the requested index when in range, and falls back to the largest discrete GPU otherwise', () => {
    assert.equal(pickGpu(0, gpus)?.index, 0)
    assert.equal(pickGpu(1, gpus)?.index, 1)
    assert.equal(pickGpu(null, gpus)?.index, 2)
    assert.equal(pickGpu(undefined, gpus)?.index, 2)
    assert.equal(pickGpu(9, gpus)?.index, 2)
    assert.equal(pickGpu(null, []), undefined)
  })
})

describe('shouldShowVramPreview', () => {
  it('hides without after estimate, shows after-only without before, and hides unchanged safe estimates', () => {
    const same = est()
    assert.equal(shouldShowVramPreview(same, null, 12 * GB, 12 * GB), false)
    assert.equal(shouldShowVramPreview(same, undefined, 12 * GB, 12 * GB), false)
    assert.equal(shouldShowVramPreview(null, same, 12 * GB, 12 * GB), true)
    assert.equal(shouldShowVramPreview(undefined, same, 12 * GB, 12 * GB), true)
    assert.equal(shouldShowVramPreview(same, { ...same }, 12 * GB, 12 * GB), false)
  })

  it('shows when any non-peak stage, RAM, or GPU capacity changes, or when VRAM/RAM is near capacity', () => {
    const before = est()
    assert.equal(shouldShowVramPreview(before, est({ finishing: 4 * GB }), 12 * GB, 12 * GB), true)
    assert.equal(shouldShowVramPreview(before, est({ ram: 0 }), 12 * GB, 12 * GB), true)
    assert.equal(shouldShowVramPreview(before, { ...before }, 12 * GB, 8 * GB), true)

    const nearVram = est({ generating: 11.2 * GB })
    assert.equal(shouldShowVramPreview(nearVram, { ...nearVram }, 12 * GB, 12 * GB), true)

    const nearRam = est({ ram: 30 * GB, ram_total: 32 * GB })
    assert.equal(shouldShowVramPreview(nearRam, { ...nearRam }, 12 * GB, 12 * GB), true)
  })
})
