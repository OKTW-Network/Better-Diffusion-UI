import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  SIZE_PRESETS,
  formatStageDuration,
  ignoresNegativePrompt,
  jobProgress,
  lockedDimensionBounds,
  matchesSizePreset,
  removeDeletedModel,
  resolveAspectRatio,
  resolveEffectiveComponents,
  scaleLockedDimensions,
  setModelComponent,
  sizePresetsForOrientation,
  type GenerationSettings,
} from '../src/lib/generation.ts'
import type { Job, ModelsCatalog } from '../src/api/client.ts'

it('ignores the negative prompt only where the pipeline skips its CFG branch', () => {
  const skips = { negative_guides_below_one: false }
  const guides = { negative_guides_below_one: true }
  for (const arch of [skips, guides, undefined]) {
    assert.equal(ignoresNegativePrompt(arch, 1), true)
    assert.equal(ignoresNegativePrompt(arch, 1.5), false)
  }
  assert.equal(ignoresNegativePrompt(skips, 0), true)
  assert.equal(ignoresNegativePrompt(undefined, 0), false)
  assert.equal(ignoresNegativePrompt(guides, 0), false)
  assert.equal(ignoresNegativePrompt(guides, 0.5), false)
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

  it('derives reciprocal presets for portrait and landscape orientations', () => {
    const portrait = sizePresetsForOrientation('portrait')
    const landscape = sizePresetsForOrientation('landscape')
    assert.equal(portrait.length, 4)
    assert.equal(landscape.length, 4)
    for (let i = 0; i < portrait.length; i++) {
      assert.equal(landscape[i].w, portrait[i].h)
      assert.equal(landscape[i].h, portrait[i].w)
      assert.equal(landscape[i].ratio, 1 / portrait[i].ratio)
    }
    const preset43 = landscape.find((p) => p.label === '4:3')!
    assert.deepEqual(preset43, { label: '4:3', w: 1152, h: 896, ratio: 4 / 3 })
    assert.equal(matchesSizePreset(preset43, 1152, 896), true)
    assert.equal(resolveAspectRatio(1152, 896), 4 / 3)
  })
})

it('resets prediction only when the primary model slot changes', () => {
  const base: GenerationSettings = {
    architecture: 'sdxl',
    components: { checkpoint: 'old.safetensors', vae: 'vae1.safetensors' },
    loras: [],
    width: 1024,
    height: 1024,
    steps: 25,
    cfg: 7,
    sampler: 'Euler a',
    scheduler: null,
    prediction: 'epsilon',
    seed: null,
  }

  const afterCheckpoint = setModelComponent(base, 'checkpoint', 'vpred.safetensors')
  assert.equal(afterCheckpoint.components?.checkpoint, 'vpred.safetensors')
  assert.equal(afterCheckpoint.prediction, null)

  const afterDiffusionModel = setModelComponent(base, 'diffusion_model', 'unet.safetensors')
  assert.equal(afterDiffusionModel.components?.diffusion_model, 'unet.safetensors')
  assert.equal(afterDiffusionModel.prediction, null)

  const afterVae = setModelComponent(base, 'vae', 'vae2.safetensors')
  assert.equal(afterVae.components?.vae, 'vae2.safetensors')
  assert.equal(afterVae.prediction, 'epsilon')
})

it('resets prediction when deleting the active or implicit-default primary model, not VAE or LoRA', () => {
  const arch = {
    lora_folder: 'sdxl/lora',
    slots: [
      { key: 'checkpoint', label: 'Checkpoint', folder: 'sdxl/checkpoint', required: true, default_files: [] },
      { key: 'vae', label: 'VAE', folder: 'sdxl/vae', required: false, default_files: [] },
    ],
  }
  const files = {
    'sdxl/checkpoint': ['default.safetensors', 'other.safetensors'],
    'sdxl/vae': ['vae1.safetensors'],
  }
  const base: GenerationSettings = {
    architecture: 'sdxl',
    components: { checkpoint: 'other.safetensors', vae: 'vae1.safetensors' },
    loras: [{ file: 'style.safetensors', weight: 1 }],
    width: 1024,
    height: 1024,
    steps: 25,
    cfg: 7,
    sampler: 'Euler a',
    scheduler: null,
    prediction: 'epsilon',
    seed: null,
  }

  const deletedExplicit = removeDeletedModel(base, arch, 'sdxl/checkpoint', 'other.safetensors', files)
  assert.equal(deletedExplicit.components?.checkpoint, undefined)
  assert.equal(deletedExplicit.components?.vae, 'vae1.safetensors')
  assert.equal(deletedExplicit.prediction, null)

  const implicitBase: GenerationSettings = { ...base, components: {} }
  const deletedImplicit = removeDeletedModel(implicitBase, arch, 'sdxl/checkpoint', 'default.safetensors', files)
  assert.equal(deletedImplicit.prediction, null)

  const deletedOtherCkpt = removeDeletedModel(base, arch, 'sdxl/checkpoint', 'default.safetensors', files)
  assert.equal(deletedOtherCkpt, base)

  const deletedVae = removeDeletedModel(base, arch, 'sdxl/vae', 'vae1.safetensors', files)
  assert.equal(deletedVae.components?.vae, undefined)
  assert.equal(deletedVae.prediction, 'epsilon')

  const deletedLora = removeDeletedModel(base, arch, 'sdxl/lora', 'style.safetensors', files)
  assert.deepEqual(deletedLora.loras, [])
  assert.equal(deletedLora.prediction, 'epsilon')
})

it('keeps an explicitly cleared required component empty while filling omitted ones', () => {
  const catalog: ModelsCatalog = {
    models_dir: '/models',
    architectures: [
      {
        id: 'sdxl',
        label: 'SDXL',
        folder: 'sdxl',
        lora_folder: 'sdxl/lora',
        default_steps: 25,
        default_cfg: 7,
        dimension_multiple: 8,
        slots: [
          { key: 'checkpoint', label: 'Checkpoint', folder: 'sdxl/checkpoint', required: true, default_files: [] },
        ],
        samplers: ['Euler a'],
        default_sampler: 'Euler a',
        schedulers: { 'Euler a': ['Automatic'] },
        defaults: {},
        v_pred_unsupported_samplers: [],
        v_pred_unsupported_schedules: [],
        negative_guides_below_one: false,
      },
    ],
    files: { 'sdxl/checkpoint': ['base.safetensors'] },
  }
  assert.deepEqual(
    resolveEffectiveComponents({ architecture: 'sdxl', components: { checkpoint: '' } }, catalog),
    { checkpoint: '' },
  )
  assert.deepEqual(
    resolveEffectiveComponents({ architecture: 'sdxl', components: {} }, catalog),
    { checkpoint: 'base.safetensors' },
  )
})

describe('job status helpers', () => {
  const baseJob: Job = {
    id: 'j1',
    params: {
      architecture: 'sdxl',
      components: { checkpoint: 'm.safetensors' },
      prompt: 'cat',
      width: 1024,
      height: 1024,
      steps: 20,
      cfg: 7,
    },
    status: 'running',
    step: 0,
    stage: 'loading',
    stages: ['loading', 'encoding', 'generating', 'finishing'],
  }

  it('returns exact progress only for download, load, and denoising steps', () => {
    assert.equal(jobProgress({ ...baseJob, status: 'queued', stage: 'queued' }), null)
    assert.equal(jobProgress({ ...baseJob, stage: null }), null)
    assert.equal(jobProgress({ ...baseJob, stage: 'downloading', progress: 0.42 }), 42)
    assert.equal(jobProgress({ ...baseJob, stage: 'downloading', progress: null }), null)
    assert.equal(jobProgress({ ...baseJob, stage: 'loading', progress: 1.5 }), 100)
    assert.equal(jobProgress({ ...baseJob, stage: 'loading', progress: null }), null)
    assert.equal(jobProgress({ ...baseJob, stage: 'encoding', progress: 0.5 }), null)
    assert.equal(jobProgress({ ...baseJob, stage: 'generating', step: 0 }), null)
    assert.equal(jobProgress({ ...baseJob, stage: 'generating', step: 5, total_steps: 20 }), 25)
    assert.equal(jobProgress({ ...baseJob, stage: 'finishing', step: 20, progress: 1 }), null)
  })

  it('formats stage durations', () => {
    assert.equal(formatStageDuration(-1), '0.0s')
    assert.equal(formatStageDuration(3.24), '3.2s')
    assert.equal(formatStageDuration(65.9), '1m 05s')
  })
})
