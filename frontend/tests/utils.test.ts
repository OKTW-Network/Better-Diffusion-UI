import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  SIZE_PRESETS,
  clampDimension,
  ignoresNegativePrompt,
  lockedDimensionBounds,
  matchesSizePreset,
  maxSide,
  resolveAspectRatio,
  scaleLockedDimensions,
  sizePresetsFor,
} from '../src/lib/utils.ts'

it('ignores the negative prompt only where the pipeline skips its CFG branch', () => {
  for (const arch of ['sdxl', 'krea2_turbo', 'anima', 'moss_image'] as const) {
    assert.equal(ignoresNegativePrompt(arch, 1), true)
    assert.equal(ignoresNegativePrompt(arch, 1.5), false)
  }
  assert.equal(ignoresNegativePrompt('sdxl', 0), true)
  assert.equal(ignoresNegativePrompt('krea2_turbo', 0), true)
  assert.equal(ignoresNegativePrompt('anima', 0), false)
  assert.equal(ignoresNegativePrompt('moss_image', 0.5), false)
})

describe('dimension aspect ratio locking', () => {
  it('scales both axes, preserves presets, and snaps to multiple', () => {
    const cases: Array<{ w: number; h: number; scaledW: number; scaledH: number }> = [
      { w: 1024, h: 1024, scaledW: 1280, scaledH: 512 },
      { w: 1344, h: 768, scaledW: 1024, scaledH: 1152 },
      { w: 832, h: 1216, scaledW: 512, scaledH: 640 },
    ]

    for (const multiple of [8, 16]) {
      for (const c of cases) {
        const ratio = c.w / c.h
        assert.deepEqual(scaleLockedDimensions('width', c.w, ratio, multiple), {
          width: c.w,
          height: c.h,
        })
        assert.deepEqual(scaleLockedDimensions('height', c.h, ratio, multiple), {
          width: c.w,
          height: c.h,
        })

        const byWidth = scaleLockedDimensions('width', c.scaledW, ratio, multiple)
        assert.equal(byWidth.width % multiple, 0)
        assert.equal(byWidth.height % multiple, 0)
        assert.ok(byWidth.width >= 256 && byWidth.width <= 2048)
        assert.ok(byWidth.height >= 256 && byWidth.height <= 2048)

        const byHeight = scaleLockedDimensions('height', c.scaledH, ratio, multiple)
        assert.equal(byHeight.width % multiple, 0)
        assert.equal(byHeight.height % multiple, 0)
        assert.ok(byHeight.width >= 256 && byHeight.width <= 2048)
        assert.ok(byHeight.height >= 256 && byHeight.height <= 2048)
      }
    }
  })

  it('clamps bounds and out-of-range edits within [256, 2048]', () => {
    for (const multiple of [8, 16]) {
      for (const ratio of [1, 1344 / 768, 832 / 1216, 256 / 2048, 2048 / 256]) {
        const bounds = lockedDimensionBounds(ratio, multiple)
        assert.ok(bounds.minWidth >= 256 && bounds.minWidth <= bounds.maxWidth && bounds.maxWidth <= 2048)
        assert.ok(bounds.minHeight >= 256 && bounds.minHeight <= bounds.maxHeight && bounds.maxHeight <= 2048)
        assert.equal(bounds.minWidth % multiple, 0)
        assert.equal(bounds.maxWidth % multiple, 0)
        assert.equal(bounds.minHeight % multiple, 0)
        assert.equal(bounds.maxHeight % multiple, 0)

        const atMinW = scaleLockedDimensions('width', 0, ratio, multiple)
        const atMaxW = scaleLockedDimensions('width', 9999, ratio, multiple)
        const atMinH = scaleLockedDimensions('height', 0, ratio, multiple)
        const atMaxH = scaleLockedDimensions('height', 9999, ratio, multiple)

        assert.equal(atMinW.width, bounds.minWidth)
        assert.equal(atMaxW.width, bounds.maxWidth)
        assert.equal(atMinH.height, bounds.minHeight)
        assert.equal(atMaxH.height, bounds.maxHeight)

        for (const res of [atMinW, atMaxW, atMinH, atMaxH]) {
          assert.ok(res.width >= 256 && res.width <= 2048)
          assert.ok(res.height >= 256 && res.height <= 2048)
        }
      }
    }
  })

  it('handles extreme ratios and invalid inputs without NaN or out-of-range values', () => {
    for (const ratio of [0.01, 100, NaN, 0, -1, Infinity, -Infinity]) {
      const bounds = lockedDimensionBounds(ratio, 16)
      assert.ok(Number.isFinite(bounds.minWidth) && bounds.minWidth >= 256)
      assert.ok(Number.isFinite(bounds.maxWidth) && bounds.maxWidth <= 2048)
      assert.ok(bounds.minWidth <= bounds.maxWidth)
      assert.ok(bounds.minHeight <= bounds.maxHeight)

      for (const value of [NaN, 0, -500, Infinity]) {
        const res = scaleLockedDimensions('width', value, ratio, 16)
        assert.ok(Number.isFinite(res.width) && res.width >= 256 && res.width <= 2048)
        assert.ok(Number.isFinite(res.height) && res.height >= 256 && res.height <= 2048)
      }
    }

    assert.deepEqual(scaleLockedDimensions('width', NaN, 0, 8), { width: 1024, height: 1024 })
    assert.deepEqual(scaleLockedDimensions('height', -100, -1, 8), { width: 256, height: 256 })

    for (const bad of [0, -1, NaN, Infinity, -Infinity]) {
      assert.equal(resolveAspectRatio(bad, 1024), 1)
      assert.equal(resolveAspectRatio(1024, bad), 1)
    }
  })

  it('uses nominal preset ratios when locking and scaling dimensions', () => {
    const preset34 = SIZE_PRESETS.find((p) => p.label === '3:4')!

    for (const multiple of [8, 16]) {
      for (const preset of SIZE_PRESETS) {
        assert.equal(matchesSizePreset(preset, preset.w, preset.h, multiple), true)
        assert.equal(resolveAspectRatio(preset.w, preset.h, multiple), preset.ratio)
      }

      const locked34 = resolveAspectRatio(preset34.w, preset34.h, multiple)
      assert.equal(locked34, 3 / 4)
      assert.deepEqual(scaleLockedDimensions('height', 1280, locked34, multiple), {
        width: 960,
        height: 1280,
      })
      assert.equal(matchesSizePreset(preset34, 960, 1280, multiple), true)
      assert.equal(matchesSizePreset(preset34, 992, 1280, multiple), false)

      assert.deepEqual(
        scaleLockedDimensions('height', 1200, resolveAspectRatio(832, 1216, multiple), multiple),
        { width: 800, height: 1200 },
      )
      assert.deepEqual(
        scaleLockedDimensions('height', 1280, resolveAspectRatio(768, 1344, multiple), multiple),
        { width: 720, height: 1280 },
      )
      assert.deepEqual(
        scaleLockedDimensions('width', 1280, resolveAspectRatio(1344, 768, multiple), multiple),
        { width: 1280, height: 720 },
      )

      const swapped34 = resolveAspectRatio(1152, 896, multiple)
      assert.equal(swapped34, 4 / 3)
      assert.deepEqual(scaleLockedDimensions('width', 1280, swapped34, multiple), {
        width: 1280,
        height: 960,
      })

      assert.equal(resolveAspectRatio(992, 1280, multiple), 992 / 1280)
    }
  })
})

describe('per-architecture size limits', () => {
  it('clamps to the architecture max and uses its own presets', () => {
    assert.equal(clampDimension(9999, 32, 6272), 6272)
    assert.equal(clampDimension(4096, 8), 2048)
    const maxArea = 20 * 1024 * 1024
    assert.deepEqual(scaleLockedDimensions('width', 9999, 16 / 9, 32, 6272, maxArea), { width: 6080, height: 3424 })
    for (const ratio of [1, 2 / 3, 16 / 9, 9 / 16, 6272 / 2688, 1.37]) {
      for (const axis of ['width', 'height'] as const) {
        const { width, height } = scaleLockedDimensions(axis, 9999, ratio, 32, 6272, maxArea)
        assert.ok(width * height <= maxArea, `${axis} ${ratio}: ${width}x${height}`)
      }
    }
    assert.equal(maxSide(3072, 32, 6272, maxArea), 6272)
    // in-range sizes, as history apply-size passes every one through, come back unchanged
    assert.deepEqual(scaleLockedDimensions('width', 4096, 4096 / 5120, 32, 6272, maxArea), { width: 4096, height: 5120 })
    assert.equal(maxSide(6272, 32, 6272, maxArea), 3328)

    const presets = sizePresetsFor({
      size_presets: [{ label: '16:9', width: 5472, height: 3072 }],
    } as Parameters<typeof sizePresetsFor>[0])
    assert.deepEqual(presets, [{ label: '16:9', w: 5472, h: 3072, ratio: 5472 / 3072 }])
    assert.equal(resolveAspectRatio(5472, 3072, 32, presets), 5472 / 3072)
    assert.equal(sizePresetsFor(undefined), SIZE_PRESETS)
  })
})
