import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import type { ArchitectureInfo, ModelsCatalog, Profile, SystemSettings } from '../src/api/client.ts'
import { switchArchitecture, type GenerationSettings } from '../src/lib/generation.ts'
import {
  applyProfileToGeneration,
  applyProfileToSystem,
  captureProfilePayload,
  computeProfileDiff,
  draftArchIsKnown,
  groupCheckState,
  imageParamsProfile,
  libraryModelProfile,
  mergeProfileDraft,
  missingFilesForField,
  savedFieldsOf,
  toggleGroupSelection,
  type ProfileFieldKey,
} from '../src/lib/profiles.ts'

const SDXL: ArchitectureInfo = {
  id: 'sdxl',
  label: 'SDXL',
  folder: 'sdxl',
  lora_folder: 'sdxl/lora',
  default_steps: 25,
  default_cfg: 7,
  dimension_multiple: 8,
  slots: [
    { key: 'checkpoint', label: 'Checkpoint', folder: 'sdxl/checkpoint', required: true, default_files: [] },
    { key: 'vae', label: 'VAE', folder: 'sdxl/vae', required: false, default_files: ['sdxl-vae.safetensors'] },
  ],
  samplers: ['Euler a', 'DPM++ 2M', 'DPM2'],
  default_sampler: 'Euler a',
  schedulers: {
    'Euler a': ['Automatic', 'Karras'],
    'DPM++ 2M': ['Automatic', 'Karras'],
    DPM2: ['Automatic', 'Karras'],
  },
  defaults: { clip_skip: 2, prediction: 'auto', cfg_rescale: 0, a1111_prompt: true },
  v_pred_unsupported_samplers: ['DPM2'],
  v_pred_unsupported_schedules: ['Karras'],
  negative_guides_below_one: false,
  caches: [
    { method: 'deepcache', interval: 3, branch: 0, warmup: 3, tail: 1 },
    { method: 'teacache', threshold: 0.2, warmup: 3, tail: 1 },
  ],
}

const ANIMA: ArchitectureInfo = {
  id: 'anima',
  label: 'Anima',
  folder: 'anima',
  lora_folder: 'anima/lora',
  default_steps: 30,
  default_cfg: 4,
  dimension_multiple: 16,
  slots: [
    { key: 'diffusion_model', label: 'Diffusion', folder: 'anima/transformer', required: true, default_files: [] },
  ],
  samplers: ['Euler'],
  default_sampler: 'Euler',
  schedulers: { Euler: ['Simple'] },
  defaults: { shift: 3, a1111_prompt: true, skip_layers: [], slg_layers: [], slg_scale: 0, skip_layer_start: 0, skip_layer_stop: 1 },
  v_pred_unsupported_samplers: [],
  v_pred_unsupported_schedules: [],
  dit_layers: 28,
  negative_guides_below_one: false,
  caches: [{ method: 'teacache', threshold: 0.4, warmup: 3, tail: 1 }],
}

const MOSS: ArchitectureInfo = {
  id: 'moss',
  label: 'MOSS-Image',
  folder: 'moss',
  lora_folder: 'moss/lora',
  default_steps: 25,
  default_cfg: 3.5,
  dimension_multiple: 16,
  slots: [
    { key: 'diffusion_model', label: 'Diffusion', folder: 'moss/transformer', required: true, default_files: [] },
  ],
  samplers: ['Euler', 'UniPC'],
  default_sampler: 'Euler',
  schedulers: {
    Euler: ['Automatic', 'Simple'],
    UniPC: ['Simple', 'Automatic'],
  },
  defaults: { shift: 3, a1111_prompt: true },
  v_pred_unsupported_samplers: [],
  v_pred_unsupported_schedules: [],
  negative_guides_below_one: false,
}

const CATALOG: ModelsCatalog = {
  models_dir: '/models',
  architectures: [SDXL, ANIMA, MOSS],
  files: {
    'sdxl/checkpoint': ['base.safetensors'],
    'sdxl/vae': [],
    'sdxl/lora': ['detail.safetensors'],
    'anima/transformer': ['anima.safetensors'],
    'anima/lora': [],
    'moss/transformer': ['moss.safetensors'],
    'moss/lora': [],
  },
}

const BASE_GEN: GenerationSettings = {
  architecture: 'sdxl',
  components: { checkpoint: 'base.safetensors' },
  loras: [{ file: 'detail.safetensors', weight: 0.8 }],
  width: 1024,
  height: 1024,
  steps: 25,
  cfg: 7,
  sampler: 'Euler a',
  scheduler: 'Automatic',
  seed: '12345',
  clip_skip: 2,
  prediction: 'auto',
  cfg_rescale: 0,
  a1111_prompt: true,
}

const BASE_SYS: SystemSettings = {
  device_index: 0,
  compute_dtype: 'auto',
  vae_dtype: 'auto',
  cpu_offload: 'model',
  vae_tiling: true,
  vae_tile_size: 512,
  torch_compile: false,
  quant_matmul: false,
  lora_fuse: false,
  tunable_op: false,
  fast_safetensors: true,
  cpu_rng: true,
}

describe('profile group tri-state selection', () => {
  it('computes checked, unchecked, and indeterminate states and toggles groups', () => {
    const sel = new Set<ProfileFieldKey>([
      'base_model',
      'clip_skip',
      'loras',
      'dimensions',
      'sampler',
      'steps',
      'cfg',
    ])
    const available = new Set<ProfileFieldKey>([...sel, 'seed', 'cpu_offload'])
    assert.equal(groupCheckState('sampling', sel, available), 'indeterminate')
    assert.equal(groupCheckState('dimensions', sel, available), 'checked')
    assert.equal(groupCheckState('system', sel, available), 'unchecked')

    const toggled = toggleGroupSelection('sampling', sel, available)
    assert.equal(toggled.has('seed'), true)
    assert.equal(groupCheckState('sampling', toggled, available), 'checked')
    const cleared = toggleGroupSelection('sampling', toggled, available)
    assert.equal(groupCheckState('sampling', cleared, available), 'unchecked')
  })
})

describe('captureProfilePayload', () => {
  it('omits unchecked fields, preserves explicit nulls, and drops unsupported arch options', () => {
    const gen: GenerationSettings = {
      ...BASE_GEN,
      seed: null,
      shift: 3,
      batch_size: 4,
      batch_count: 3,
      batch_seed_mode: 'random',
    }
    const sys: SystemSettings = { ...BASE_SYS, device_index: null }
    const payload = captureProfilePayload(
      new Set<ProfileFieldKey>([
        'base_model',
        'seed',
        'shift',
        'batch_size',
        'batch_count',
        'batch_seed_mode',
        'device_index',
        'vae_tiling',
      ]),
      gen,
      'ignored prompt',
      'ignored neg',
      sys,
      SDXL,
    )
    assert.deepEqual(payload.generation, {
      architecture: 'sdxl',
      components: { checkpoint: 'base.safetensors' },
      seed: null,
      batch_size: 4,
      batch_count: 3,
      batch_seed_mode: 'random',
    })
    assert.deepEqual(payload.system, {
      device_index: null,
      vae_tiling: true,
      vae_tile_size: 512,
    })
    assert.equal('prompt' in payload.generation, false)
    assert.equal('shift' in payload.generation, false)
  })

  it('preserves omitted sub-keys of hand-written partial profiles unless edited', () => {
    const partial: Pick<Profile, 'generation' | 'system'> = {
      generation: { width: 832 },
      system: {},
    }
    const kept = captureProfilePayload(
      savedFieldsOf(partial),
      { ...BASE_GEN, width: 832, height: 1216 },
      'p',
      '',
      BASE_SYS,
      SDXL,
      { preserveOmittedFrom: partial, editedKeys: new Set() },
    )
    assert.deepEqual(kept.generation, { width: 832 })

    const updated = captureProfilePayload(
      savedFieldsOf(partial),
      { ...BASE_GEN, width: 832, height: 1216 },
      'p',
      '',
      BASE_SYS,
      SDXL,
      { preserveOmittedFrom: partial, editedKeys: new Set(['height']) },
    )
    assert.deepEqual(updated.generation, { width: 832, height: 1216 })
  })
})

describe('applyProfileToGeneration and applyProfileToSystem', () => {
  it('cross-arch model-only resets sampling and clears incompatible LoRAs', () => {
    const profile: Pick<Profile, 'generation'> = {
      generation: {
        architecture: 'anima',
        components: { diffusion_model: 'anima.safetensors' },
      },
    }
    const next = applyProfileToGeneration(
      { genParams: { ...BASE_GEN, width: 1000 }, prompt: 'keep', negativePrompt: 'neg', lockedRatio: null, showNegative: false },
      profile,
      new Set<ProfileFieldKey>(['base_model']),
      CATALOG,
    )
    assert.equal(next.genParams.architecture, 'anima')
    assert.deepEqual(next.genParams.components, { diffusion_model: 'anima.safetensors' })
    assert.deepEqual(next.genParams.loras, [])
    assert.equal(next.genParams.steps, ANIMA.default_steps)
    assert.equal(next.genParams.cfg, ANIMA.default_cfg)
    assert.equal(next.genParams.sampler, 'Euler')
    assert.equal(next.genParams.scheduler, null)
    assert.equal(next.genParams.width % 16, 0)
    assert.equal(next.prompt, 'keep')
  })

  it('cross-arch model + sampling keeps profile sampling over arch defaults', () => {
    const profile: Pick<Profile, 'generation'> = {
      generation: {
        architecture: 'anima',
        components: { diffusion_model: 'anima.safetensors' },
        steps: 42,
        cfg: 5.5,
        batch_size: 4,
        batch_count: 3,
        batch_seed_mode: 'random',
      },
    }
    const next = applyProfileToGeneration(
      { genParams: BASE_GEN, prompt: 'p', negativePrompt: '', lockedRatio: null, showNegative: false },
      profile,
      new Set<ProfileFieldKey>(['base_model', 'steps', 'cfg', 'batch_size', 'batch_count', 'batch_seed_mode']),
      CATALOG,
    )
    assert.equal(next.genParams.steps, 42)
    assert.equal(next.genParams.cfg, 5.5)
    assert.equal(next.genParams.batch_size, 4)
    assert.equal(next.genParams.batch_count, 3)
    assert.equal(next.genParams.batch_seed_mode, 'random')
  })

  it('applies partial dimensions (width only) clamped to arch multiple', () => {
    const next = applyProfileToGeneration(
      { genParams: { ...BASE_GEN, width: 1024, height: 768 }, prompt: 'p', negativePrompt: '', lockedRatio: null, showNegative: false },
      { generation: { width: 830 } },
      new Set<ProfileFieldKey>(['dimensions']),
      CATALOG,
    )
    assert.equal(next.genParams.width, 832)
    assert.equal(next.genParams.height, 768)
  })

  it('replaces LoRA list (including empty clearing) and respects explicit null vs omitted seed', () => {
    const withEmptyLora = applyProfileToGeneration(
      { genParams: BASE_GEN, prompt: 'p', negativePrompt: '', lockedRatio: null, showNegative: false },
      { generation: { loras: [], seed: null } },
      new Set<ProfileFieldKey>(['loras', 'seed']),
      CATALOG,
    )
    assert.deepEqual(withEmptyLora.genParams.loras, [])
    assert.equal(withEmptyLora.genParams.seed, null)

    const withoutSeed = applyProfileToGeneration(
      { genParams: BASE_GEN, prompt: 'p', negativePrompt: '', lockedRatio: null, showNegative: false },
      { generation: { steps: 30 } },
      new Set<ProfileFieldKey>(['steps', 'seed']),
      CATALOG,
    )
    assert.equal(withoutSeed.genParams.steps, 30)
    assert.equal(withoutSeed.genParams.seed, '12345')
  })

  it('patches only selected system fields and returns null when none apply or match', () => {
    assert.equal(
      applyProfileToSystem(BASE_SYS, { system: { cpu_offload: 'streaming' } }, new Set(['steps'])),
      null,
    )
    assert.equal(
      applyProfileToSystem(BASE_SYS, { system: { cpu_offload: BASE_SYS.cpu_offload } }, new Set(['cpu_offload'])),
      null,
    )
    const next = applyProfileToSystem(
      BASE_SYS,
      { system: { cpu_offload: 'streaming', device_index: null } },
      new Set(['cpu_offload', 'device_index']),
    )
    assert.equal(next?.cpu_offload, 'streaming')
    assert.equal(next?.device_index, null)
    assert.equal(next?.vae_tiling, BASE_SYS.vae_tiling)
  })

  it('preserves prediction on same-arch base_model unless primary component changes', () => {
    const withVPred: GenerationSettings = { ...BASE_GEN, prediction: 'v_prediction' }
    const samePrimary = applyProfileToGeneration(
      { genParams: withVPred, prompt: 'p', negativePrompt: '', lockedRatio: null, showNegative: false },
      { generation: { architecture: 'sdxl', components: { checkpoint: 'base.safetensors', vae: 'sdxl-vae.safetensors' } } },
      new Set<ProfileFieldKey>(['base_model']),
      CATALOG,
    )
    assert.equal(samePrimary.genParams.prediction, 'v_prediction')
    assert.equal(samePrimary.genParams.components.vae, 'sdxl-vae.safetensors')

    const diffPrimary = applyProfileToGeneration(
      { genParams: withVPred, prompt: 'p', negativePrompt: '', lockedRatio: null, showNegative: false },
      { generation: { architecture: 'sdxl', components: { checkpoint: 'other.safetensors' } } },
      new Set<ProfileFieldKey>(['base_model']),
      CATALOG,
    )
    assert.equal(diffPrimary.genParams.prediction, null)
  })

  it('applies scheduler-only profiles without requiring sampler', () => {
    const next = applyProfileToGeneration(
      { genParams: BASE_GEN, prompt: 'p', negativePrompt: '', lockedRatio: null, showNegative: false },
      { generation: { scheduler: 'Karras' } },
      new Set<ProfileFieldKey>(['sampler']),
      CATALOG,
    )
    assert.equal(next.genParams.sampler, 'Euler a')
    assert.equal(next.genParams.scheduler, 'Karras')
  })

  it('does not leak workspace prediction or LoRAs into mergeProfileDraft for profiles with base_model', () => {
    const vPredWorkspace: GenerationSettings = { ...BASE_GEN, prediction: 'v_prediction' }
    const sdxlProfile: Pick<Profile, 'generation' | 'system'> = {
      generation: {
        architecture: 'sdxl',
        components: { checkpoint: 'base.safetensors' },
        sampler: 'DPM2',
        scheduler: 'Karras',
      },
      system: {},
    }
    const sdxlDraft = mergeProfileDraft(sdxlProfile, vPredWorkspace, BASE_SYS, CATALOG)
    assert.equal(sdxlDraft.gen.prediction, null)
    assert.equal(sdxlDraft.gen.sampler, 'DPM2')
    assert.equal(sdxlDraft.gen.scheduler, 'Karras')
    const recaptured = captureProfilePayload(
      savedFieldsOf(sdxlProfile),
      sdxlDraft.gen,
      'p',
      '',
      sdxlDraft.sys,
      SDXL,
    )
    assert.equal(recaptured.generation.sampler, 'DPM2')
    assert.equal(recaptured.generation.scheduler, 'Karras')

    const animaProfile: Pick<Profile, 'generation' | 'system'> = {
      generation: {
        architecture: 'anima',
        components: { diffusion_model: 'anima.safetensors' },
      },
      system: {},
    }
    const animaDraft = mergeProfileDraft(animaProfile, BASE_GEN, BASE_SYS, CATALOG)
    assert.deepEqual(animaDraft.gen.loras, [])
  })

  it('round-trips partial cross-arch profile through mergeProfileDraft and captureProfilePayload', () => {
    const partial: Pick<Profile, 'generation' | 'system'> = {
      generation: {
        sampler: 'DPM2',
        scheduler: 'Karras',
        shift: 4.5,
        skip_layers: [7, 8],
        slg_layers: [10],
        slg_scale: 2.5,
        skip_layer_start: 0.1,
        skip_layer_stop: 0.8,
      },
      system: {},
    }
    const draft = mergeProfileDraft(partial, BASE_GEN, BASE_SYS, CATALOG)
    assert.equal(draft.gen.sampler, 'DPM2')
    assert.equal(draft.gen.scheduler, 'Karras')
    const captured = captureProfilePayload(
      savedFieldsOf(partial),
      draft.gen,
      'p',
      '',
      draft.sys,
      SDXL,
      { filterByArch: false },
    )
    assert.deepEqual(captured.generation, partial.generation)
  })

  it('keeps the settings of a hand-written profile that names a model but no architecture', () => {
    const profile: Pick<Profile, 'generation' | 'system'> = {
      generation: {
        components: { checkpoint: 'base.safetensors' },
        sampler: 'DPM2',
        scheduler: 'Karras',
        clip_skip: 1,
      },
      system: {},
    }
    const saved = savedFieldsOf(profile)
    const workspace: GenerationSettings = { ...BASE_GEN, architecture: 'anima', components: {} }
    const draft = mergeProfileDraft(profile, workspace, BASE_SYS, CATALOG)
    const filterByArch = draftArchIsKnown(profile, saved, false)
    const captured = captureProfilePayload(saved, draft.gen, 'p', '', draft.sys, ANIMA, {
      filterByArch,
      preserveOmittedFrom: profile,
    })
    assert.deepEqual(captured.generation, profile.generation)

    assert.equal(draftArchIsKnown(profile, saved, true), true)
    assert.equal(draftArchIsKnown({ generation: { steps: 20 }, system: {} }, new Set(['base_model']), false), true)
  })

  it('keeps auto scheduler (null) when applying a prompt-only profile', () => {
    const mossGen: GenerationSettings = {
      ...BASE_GEN,
      architecture: 'moss',
      components: { diffusion_model: 'moss.safetensors' },
      sampler: 'UniPC',
      scheduler: null,
    }
    const promptProfile: Pick<Profile, 'generation'> = { generation: { prompt: 'new prompt' } }
    const next = applyProfileToGeneration(
      { genParams: mossGen, prompt: 'old', negativePrompt: '', lockedRatio: null, showNegative: false },
      promptProfile,
      new Set<ProfileFieldKey>(['prompt']),
      CATALOG,
    )
    assert.equal(next.prompt, 'new prompt')
    assert.equal(next.genParams.sampler, 'UniPC')
    assert.equal(next.genParams.scheduler, null)
  })

  it('clamps the untouched skip-layer bound when applying a partial start or stop', () => {
    const animaGen: GenerationSettings = {
      ...BASE_GEN,
      architecture: 'anima',
      components: { diffusion_model: 'anima.safetensors' },
      skip_layer_start: 0.1,
      skip_layer_stop: 0.5,
    }
    const startOnly = applyProfileToGeneration(
      { genParams: animaGen, prompt: 'p', negativePrompt: '', lockedRatio: null, showNegative: false },
      { generation: { skip_layer_start: 0.7 } },
      new Set<ProfileFieldKey>(['skip_layers']),
      CATALOG,
    )
    assert.equal(startOnly.genParams.skip_layer_start, 0.7)
    assert.equal(startOnly.genParams.skip_layer_stop, 0.7)

    const stopOnly = applyProfileToGeneration(
      { genParams: animaGen, prompt: 'p', negativePrompt: '', lockedRatio: null, showNegative: false },
      { generation: { skip_layer_stop: 0.05 } },
      new Set<ProfileFieldKey>(['skip_layers']),
      CATALOG,
    )
    assert.equal(stopOnly.genParams.skip_layer_start, 0.05)
    assert.equal(stopOnly.genParams.skip_layer_stop, 0.05)
  })

  it('keeps the cache method across an architecture switch with the new defaults, or turns it off', () => {
    const switched = (cache: GenerationSettings['cache']) =>
      switchArchitecture({ ...BASE_GEN, cache }, ANIMA, SDXL, CATALOG).cache
    assert.deepEqual(switched({ method: 'teacache', threshold: 0.35, warmup: 5, tail: 2 }), ANIMA.caches?.[0])
    assert.equal(switched({ method: 'deepcache', interval: 3, branch: 0, warmup: 3, tail: 1 }), null)
    assert.equal(switched(null), null)
  })

  it('saves and restores a tuned cache and a cache that is off', () => {
    const only = new Set<ProfileFieldKey>(['cache'])
    const tuned: GenerationSettings = {
      ...BASE_GEN,
      cache: { method: 'teacache', threshold: 0.35, warmup: 5, tail: 2 },
    }
    const off: GenerationSettings = { ...BASE_GEN, cache: null }
    for (const [saved, current] of [
      [tuned, off],
      [off, tuned],
    ]) {
      const profile = captureProfilePayload(only, saved, 'p', '', BASE_SYS, SDXL)
      assert.deepEqual([...savedFieldsOf(profile)], ['cache'])
      const next = applyProfileToGeneration(
        { genParams: current, prompt: 'p', negativePrompt: '', lockedRatio: null, showNegative: false },
        profile,
        only,
        CATALOG,
      )
      assert.deepEqual(next.genParams.cache, saved.cache)
    }
  })
})

function diffOf(genParams: GenerationSettings, generation: Profile['generation']) {
  const profile = { generation, system: {} }
  const diff = computeProfileDiff(
    { genParams, prompt: 'p', negativePrompt: '', system: BASE_SYS },
    profile,
    savedFieldsOf(profile),
    CATALOG,
  )
  return { ...diff, reasons: new Map(diff.entries.map((e) => [e.field, e.reason])) }
}

describe('savedFieldsOf and computeProfileDiff', () => {
  it('detects saved fields including grouped json keys and explicit nulls', () => {
    const profile: Profile = {
      id: 'p1',
      name: 'Test',
      notes: 'n',
      generation: { steps: 25, seed: null, sampler: 'Euler a', scheduler: 'Karras' },
      system: { vae_tiling: false, vae_tile_size: 256, cpu_offload: 'off' },
    }
    assert.deepEqual([...savedFieldsOf(profile)].toSorted(), ['cpu_offload', 'sampler', 'seed', 'steps', 'vae_tiling'])
  })

  it('diffs only changed fields, tags arch resets, flags missing files, and diffs system patch', () => {
    const profile: Pick<Profile, 'generation' | 'system'> = {
      generation: {
        architecture: 'anima',
        components: { diffusion_model: 'missing-model.safetensors' },
        width: 1024, // unchanged
        seed: null, // fixed '12345' -> random null
        batch_size: 4,
        batch_count: 3,
        batch_seed_mode: 'random',
      },
      system: {
        cpu_offload: 'streaming',
      },
    }
    const diff = computeProfileDiff(
      {
        genParams:BASE_GEN,
        prompt: 'hello',
        negativePrompt: '',
        system: BASE_SYS,
      },
      profile,
      savedFieldsOf(profile),
      CATALOG,
    )
    const byField = new Map(diff.entries.map((e) => [e.field, e]))
    assert.equal(diff.unchangedCount, 1) // dimensions stayed 1024x1024
    assert.equal(byField.has('dimensions'), false)
    assert.deepEqual(byField.get('base_model')?.missingFiles, ['missing-model.safetensors'])
    assert.equal(byField.get('seed')?.before, '12345')
    assert.equal(byField.get('seed')?.after, null)
    assert.equal(byField.get('batch_size')?.after, 4)
    assert.equal(byField.get('batch_count')?.after, 3)
    assert.equal(byField.get('batch_seed_mode')?.after, 'random')
    assert.equal(byField.get('steps')?.reason, 'reset')
    assert.equal(byField.get('loras')?.reason, 'reset')
    assert.equal(byField.get('cpu_offload')?.after, 'streaming')
    assert.equal(diff.nextSystem?.cpu_offload, 'streaming')
  })

  it('treats omitted LoRA weight as default 1.0 in diff', () => {
    const profile: Pick<Profile, 'generation' | 'system'> = {
      generation: { loras: [{ file: 'detail.safetensors' }] },
      system: {},
    }
    const diff = computeProfileDiff(
      {
        genParams:{ ...BASE_GEN, loras: [{ file: 'detail.safetensors', weight: 1 }] },
        prompt: 'hello',
        negativePrompt: '',
        system: BASE_SYS,
      },
      profile,
      savedFieldsOf(profile),
      CATALOG,
    )
    assert.equal(diff.entries.length, 0)
    assert.equal(diff.unchangedCount, 1)
  })

  it('reports unsupported arch options and sampler as unsupportedFields instead of unchanged', () => {
    const mossGen: GenerationSettings = {
      ...BASE_GEN,
      architecture: 'moss',
      components: { diffusion_model: 'moss.safetensors' },
      sampler: 'UniPC',
      scheduler: null,
    }
    const optsProfile: Pick<Profile, 'generation' | 'system'> = {
      generation: { clip_skip: 2, cfg_rescale: 0.5 },
      system: {},
    }
    const optsDiff = computeProfileDiff(
      { genParams:mossGen, prompt: 'p', negativePrompt: '', system: BASE_SYS },
      optsProfile,
      savedFieldsOf(optsProfile),
      CATALOG,
    )
    assert.equal(optsDiff.entries.length, 0)
    assert.equal(optsDiff.unchangedCount, 0)
    assert.deepEqual(optsDiff.unsupportedFields.toSorted(), ['cfg_rescale', 'clip_skip'])

    const samplerProfile: Pick<Profile, 'generation' | 'system'> = {
      generation: { sampler: 'DPM2' },
      system: {},
    }
    const applied = applyProfileToGeneration(
      { genParams: mossGen, prompt: 'p', negativePrompt: '', lockedRatio: null, showNegative: false },
      samplerProfile,
      savedFieldsOf(samplerProfile),
      CATALOG,
    )
    assert.equal(applied.genParams.sampler, 'UniPC')
    assert.equal(applied.genParams.scheduler, null)

    const samplerDiff = computeProfileDiff(
      { genParams:mossGen, prompt: 'p', negativePrompt: '', system: BASE_SYS },
      samplerProfile,
      savedFieldsOf(samplerProfile),
      CATALOG,
    )
    assert.equal(samplerDiff.entries.length, 0)
    assert.equal(samplerDiff.unchangedCount, 0)
    assert.deepEqual(samplerDiff.unsupportedFields, ['sampler'])
  })

  it('turns the cache off and reports it when the architecture lacks the saved method', () => {
    const animaGen: GenerationSettings = {
      ...BASE_GEN,
      architecture: 'anima',
      components: { diffusion_model: 'anima.safetensors' },
      loras: [],
      cache: { method: 'teacache', threshold: 0.4, warmup: 3, tail: 1 },
    }
    const diff = diffOf(animaGen, { cache: { method: 'deepcache', interval: 3, branch: 0, warmup: 3, tail: 1 } })
    assert.deepEqual(diff.unsupportedFields, ['cache'])
    assert.equal(diff.entries.find((e) => e.field === 'cache')?.after, null)
  })

  it('previews a stored schedule that comes back once the prediction type allows it', () => {
    const profile: Pick<Profile, 'generation' | 'system'> = {
      generation: { architecture: 'sdxl', components: { checkpoint: 'other.safetensors' } },
      system: {},
    }
    const diff = computeProfileDiff(
      {
        genParams: { ...BASE_GEN, scheduler: 'Karras', prediction: 'v_prediction' },
        prompt: 'p',
        negativePrompt: '',
        system: BASE_SYS,
      },
      profile,
      savedFieldsOf(profile),
      CATALOG,
    )
    const sampler = diff.entries.find((e) => e.field === 'sampler')
    assert.deepEqual(sampler?.before, { sampler: 'Euler a', scheduler: 'Automatic' })
    assert.deepEqual(sampler?.after, { sampler: 'Euler a', scheduler: 'Karras' })
    assert.equal(sampler?.reason, 'reset')
  })

  it('reports unsupported fields as skipped even when their value changes', () => {
    const toAnima = diffOf(BASE_GEN, {
      architecture: 'anima',
      components: { diffusion_model: 'anima.safetensors' },
      sampler: 'DPM2',
      clip_skip: 2,
    })
    assert.deepEqual(toAnima.unsupportedFields, ['clip_skip', 'sampler'])
    assert.equal(toAnima.reasons.get('base_model'), 'profile')
    assert.equal(toAnima.reasons.get('sampler'), 'reset')
    assert.equal(toAnima.reasons.get('clip_skip'), 'reset')

    const moss: GenerationSettings = {
      ...BASE_GEN,
      architecture: 'moss',
      components: { diffusion_model: 'moss.safetensors' },
      sampler: 'UniPC',
      scheduler: null,
    }
    const samplerOnly = diffOf(moss, { sampler: 'Euler', scheduler: 'Karras' })
    assert.deepEqual(samplerOnly.unsupportedFields, ['scheduler'])
    assert.equal(samplerOnly.reasons.get('sampler'), 'profile')
  })

  it('skips model files that fit no slot of the current architecture', () => {
    const profile: Pick<Profile, 'generation' | 'system'> = {
      generation: { components: { checkpoint: 'base.safetensors' } },
      system: {},
    }
    const anima: GenerationSettings = {
      ...BASE_GEN,
      architecture: 'anima',
      components: { diffusion_model: 'custom.safetensors' },
    }
    const applied = applyProfileToGeneration(
      { genParams: anima, prompt: 'p', negativePrompt: '', lockedRatio: null, showNegative: false },
      profile,
      savedFieldsOf(profile),
      CATALOG,
    )
    assert.deepEqual(applied.genParams.components, { diffusion_model: 'custom.safetensors' })
    const diff = diffOf(anima, profile.generation)
    assert.deepEqual(diff.unsupportedFields, ['base_model'])
    assert.equal(diff.unchangedCount, 0)
  })

  it('looks for files in every architecture when the profile names none', () => {
    const components = { checkpoint: 'gone.safetensors', diffusion_model: 'moss.safetensors' }
    assert.deepEqual(missingFilesForField('base_model', undefined, components, undefined, CATALOG), [
      'gone.safetensors',
    ])
    const loras = [{ file: 'detail.safetensors' }, { file: 'gone.safetensors' }]
    assert.deepEqual(missingFilesForField('loras', undefined, undefined, loras, CATALOG), ['gone.safetensors'])
    assert.deepEqual(missingFilesForField('loras', 'anima', undefined, loras, CATALOG), [
      'detail.safetensors',
      'gone.safetensors',
    ])
  })

  it('keeps current components on architecture-only profile and applies components-only profile', () => {
    const customGen: GenerationSettings = {
      ...BASE_GEN,
      components: { checkpoint: 'custom.safetensors', vae: 'sdxl-vae.safetensors' },
      prediction: 'v_prediction',
    }
    const archOnly = applyProfileToGeneration(
      { genParams: customGen, prompt: 'p', negativePrompt: '', lockedRatio: null, showNegative: false },
      { generation: { architecture: 'sdxl', steps: 30 } },
      new Set<ProfileFieldKey>(['base_model', 'steps']),
      CATALOG,
    )
    assert.deepEqual(archOnly.genParams.components, customGen.components)
    assert.equal(archOnly.genParams.prediction, 'v_prediction')
    assert.equal(archOnly.genParams.steps, 30)

    const compOnlyProfile: Pick<Profile, 'generation' | 'system'> = {
      generation: { components: { checkpoint: 'other.safetensors' } },
      system: {},
    }
    const compOnly = applyProfileToGeneration(
      { genParams: customGen, prompt: 'p', negativePrompt: '', lockedRatio: null, showNegative: false },
      compOnlyProfile,
      savedFieldsOf(compOnlyProfile),
      CATALOG,
    )
    assert.deepEqual(compOnly.genParams.components, { checkpoint: 'other.safetensors' })
    assert.equal(compOnly.genParams.prediction, null)

    const diff = computeProfileDiff(
      { genParams:customGen, prompt: 'p', negativePrompt: '', system: BASE_SYS },
      compOnlyProfile,
      savedFieldsOf(compOnlyProfile),
      CATALOG,
    )
    assert.deepEqual(
      diff.entries.map((e) => e.field).toSorted(),
      ['base_model', 'prediction'],
    )
  })
})

it('applies a library model without losing unrelated settings', () => {
  const current: GenerationSettings = {
    ...BASE_GEN,
    components: { checkpoint: 'base.safetensors', vae: 'my-vae.safetensors' },
    prediction: 'v_prediction',
  }
  const apply = (folder: string, name: string, arch: ArchitectureInfo, prompt = '') => {
    const meta = { default_prompt: 'masterpiece', preferred_weight: 0.6, notes: '', cover_nsfw: false }
    const profile = libraryModelProfile({ folder, name, size: 1, meta }, arch, current, prompt, CATALOG)
    return applyProfileToGeneration(
      { genParams: current, prompt, negativePrompt: '', lockedRatio: null, showNegative: false },
      profile,
      savedFieldsOf(profile),
      CATALOG,
    )
  }

  const checkpoint = apply('sdxl/checkpoint', 'new.safetensors', SDXL)
  assert.deepEqual(checkpoint.genParams.components, { checkpoint: 'new.safetensors', vae: 'my-vae.safetensors' })
  assert.deepEqual(checkpoint.genParams.loras, current.loras)
  assert.equal(checkpoint.genParams.prediction, null)
  assert.equal(checkpoint.prompt, 'masterpiece')
  assert.equal(apply('sdxl/checkpoint', 'new.safetensors', SDXL, 'a cat').prompt, 'a cat')

  const lora = apply('sdxl/lora', 'style.safetensors', SDXL)
  assert.deepEqual(lora.genParams, {
    ...current,
    loras: [
      { file: 'detail.safetensors', weight: 0.8 },
      { file: 'style.safetensors', weight: 0.6 },
    ],
  })
  assert.equal(lora.prompt, '')
  assert.deepEqual(apply('sdxl/lora', 'detail.safetensors', SDXL).genParams.loras, [
    { file: 'detail.safetensors', weight: 0.6 },
  ])

  const otherArchLora = apply('anima/lora', 'line.safetensors', ANIMA)
  assert.equal(otherArchLora.genParams.architecture, 'anima')
  assert.deepEqual(otherArchLora.genParams.components, { diffusion_model: 'anima.safetensors' })
  assert.deepEqual(otherArchLora.genParams.loras, [{ file: 'line.safetensors', weight: 0.6 }])
})

const makeModelEntry = (folder: string, name: string) => ({
  folder,
  name,
  size: 1,
  mtime: 1,
  cover: null,
  meta: {},
})

it('omits variant for variantless architectures and applies variant defaults on switch', () => {
  const onlyModel = new Set<ProfileFieldKey>(['base_model'])
  const sdxlPayload = captureProfilePayload(onlyModel, BASE_GEN, 'p', '', BASE_SYS, SDXL)
  assert.equal(Object.hasOwn(sdxlPayload.generation, 'variant'), false)

  const zArch = {
    ...ANIMA,
    id: 'z_image' as const,
    label: 'Z-Image',
    folder: 'z_image',
    lora_folder: 'z_image/lora',
    slots: [
      {
        key: 'diffusion_model',
        label: 'Diffusion Model',
        folder: 'z_image/transformer',
        required: true,
        default_files: ['z_image_bf16', 'z_image_turbo_fp32'],
      },
    ],
    variants: [
      {
        id: 'base',
        label: 'Base',
        default_steps: 28,
        default_cfg: 5,
        default_sampler: 'Euler',
        defaults: { shift: 6 },
        caches: [],
        default_files: { diffusion_model: ['z_image_bf16'] },
      },
      {
        id: 'turbo',
        label: 'Turbo',
        default_steps: 8,
        default_cfg: 1,
        default_sampler: 'Euler',
        defaults: { shift: 3 },
        caches: [],
        default_files: { diffusion_model: ['z_image_turbo_fp32'] },
      },
    ],
  }
  const cat = {
    ...CATALOG,
    architectures: [...CATALOG.architectures, zArch],
    files: { ...CATALOG.files, 'z_image/transformer': ['z_image_bf16', 'z_image_turbo_fp32'] },
  }
  const turboPayload = captureProfilePayload(
    onlyModel,
    { ...BASE_GEN, architecture: 'z_image', variant: 'turbo', components: { diffusion_model: 'z_image_turbo_fp32' } },
    'p',
    '',
    BASE_SYS,
    zArch,
  )
  assert.equal(turboPayload.generation.variant, 'turbo')

  const applied = applyProfileToGeneration(
    {
      genParams: {
        ...BASE_GEN,
        architecture: 'z_image',
        variant: 'base',
        steps: 28,
        cfg: 5,
        components: { diffusion_model: 'z_image_bf16' },
      },
      prompt: 'p',
      negativePrompt: '',
      lockedRatio: null,
      showNegative: false,
    },
    { generation: { architecture: 'z_image', variant: 'turbo' } },
    onlyModel,
    cat,
  )
  assert.equal(applied.genParams.variant, 'turbo')
  assert.equal(applied.genParams.steps, 8)
  assert.equal(applied.genParams.cfg, 1)

  // libraryModelProfile preserves Turbo when clicking custom/TE/VAE files, and switches on Base default
  const turboWorkspace: GenerationSettings = {
    ...BASE_GEN,
    architecture: 'z_image',
    variant: 'turbo',
    steps: 8,
    cfg: 1,
    components: { diffusion_model: 'z_image_turbo_fp32', vae: 'flux1_vae.safetensors' },
  }
  const customPick = libraryModelProfile(
    makeModelEntry('z_image/transformer', 'custom_turbo_q8.gguf'),
    zArch,
    turboWorkspace,
    '',
    cat,
  )
  assert.equal(customPick.generation.variant, 'turbo')
  assert.equal(customPick.generation.components?.diffusion_model, 'custom_turbo_q8.gguf')

  const vaePick = libraryModelProfile(
    makeModelEntry('z_image/vae', 'custom_vae.safetensors'),
    zArch,
    turboWorkspace,
    '',
    cat,
  )
  assert.equal(vaePick.generation.variant, 'turbo')
  assert.equal(vaePick.generation.components?.diffusion_model, 'z_image_turbo_fp32')

  const baseDefaultPick = libraryModelProfile(
    makeModelEntry('z_image/transformer', 'z_image_bf16'),
    zArch,
    turboWorkspace,
    '',
    cat,
    'base',
  )
  assert.equal(baseDefaultPick.generation.variant, 'base')
  assert.equal(baseDefaultPick.generation.components?.diffusion_model, 'z_image_bf16')

  // filterByArch: false preserves variant on a variant-only profile even on SDXL workspace
  const preservedVariant = captureProfilePayload(
    onlyModel,
    { ...BASE_GEN, architecture: 'sdxl', variant: 'turbo' },
    'p',
    '',
    BASE_SYS,
    SDXL,
    { filterByArch: false, preserveOmittedFrom: { generation: { variant: 'turbo' }, system: {} } },
  )
  assert.equal(preservedVariant.generation.variant, 'turbo')

  // Pre-variant same-arch profile (omitted variant) applied from Turbo switches back to Base
  const legacyBaseApplied = applyProfileToGeneration(
    { genParams: turboWorkspace, prompt: 'p', negativePrompt: '', lockedRatio: null, showNegative: false },
    { generation: { architecture: 'z_image', components: { diffusion_model: 'z_image_bf16' } } },
    onlyModel,
    cat,
  )
  assert.equal(legacyBaseApplied.genParams.variant, 'base')
  assert.equal(legacyBaseApplied.genParams.steps, 28)
  assert.equal(legacyBaseApplied.genParams.cfg, 5)

  // Unsupported variant-only profiles are flagged and leave workspace unchanged
  const wrongVariantDiff = computeProfileDiff(
    { genParams: turboWorkspace, prompt: 'p', negativePrompt: '', system: BASE_SYS },
    { generation: { variant: 'raw' }, system: {} },
    onlyModel,
    cat,
  )
  assert.deepEqual(wrongVariantDiff.unsupportedFields, ['base_model'])
  const sdxlVariantDiff = computeProfileDiff(
    { genParams: BASE_GEN, prompt: 'p', negativePrompt: '', system: BASE_SYS },
    { generation: { variant: 'turbo' }, system: {} },
    onlyModel,
    cat,
  )
  assert.deepEqual(sdxlVariantDiff.unsupportedFields, ['base_model'])

  // mergeProfileDraft applies variant defaults for same-arch different or omitted variants
  const legacyDraft = mergeProfileDraft(
    { generation: { architecture: 'z_image', components: { diffusion_model: 'z_image_bf16' } }, system: {} },
    turboWorkspace,
    BASE_SYS,
    cat,
  )
  assert.equal(legacyDraft.gen.variant, 'base')
  assert.equal(legacyDraft.gen.steps, 28)
  const turboDraft = mergeProfileDraft(
    { generation: { architecture: 'z_image', variant: 'turbo' }, system: {} },
    { ...turboWorkspace, variant: 'base', steps: 28, cfg: 5, components: { diffusion_model: 'z_image_bf16' } },
    BASE_SYS,
    cat,
  )
  assert.equal(turboDraft.gen.variant, 'turbo')
  assert.equal(turboDraft.gen.steps, 8)
  assert.equal(turboDraft.gen.cfg, 1)
})

it('builds a profile from image parameters with legacy sampler mapping and without false unsupported fields', () => {
  const legacyProfile = imageParamsProfile(
    {
      architecture: 'sdxl',
      components: { checkpoint: 'base.safetensors' },
      loras: [{ file: 'detail.safetensors', weight: 0.6 }],
      prompt: 'a sunset',
      negative_prompt: 'blurry',
      width: 832,
      height: 1216,
      steps: 30,
      cfg: 6,
      seed: '42',
      sampler: 'DPM++ 2M Karras',
      scheduler: null,
      cache: null,
      clip_skip: 1,
    },
    CATALOG,
  )
  const legacyDiff = computeProfileDiff(
    {
      genParams: { ...BASE_GEN, batch_size: 4, batch_count: 2 },
      prompt: 'old',
      negativePrompt: '',
      system: BASE_SYS,
    },
    legacyProfile,
    savedFieldsOf(legacyProfile),
    CATALOG,
  )
  assert.deepEqual(legacyDiff.unsupportedFields, [])
  assert.equal(legacyDiff.afterGenParams.sampler, 'DPM++ 2M')
  assert.equal(legacyDiff.afterGenParams.scheduler, 'Karras')
  assert.equal(legacyDiff.afterGenParams.clip_skip, 1)
  assert.equal(legacyDiff.afterGenParams.batch_size, 4)
  assert.equal(legacyDiff.afterGenParams.batch_count, 2)

  // Live-job snapshot with empty seed and sampler maps seed to null and avoids false sampler warning
  const liveJobProfile = imageParamsProfile(
    {
      architecture: 'anima',
      components: { diffusion_model: 'anima.safetensors' },
      loras: [],
      prompt: 'a cat',
      negative_prompt: '',
      width: 1024,
      height: 1024,
      steps: 28,
      cfg: 4,
      seed: '',
      sampler: '',
      scheduler: null,
      cache: null,
    },
    CATALOG,
  )
  const liveDiff = computeProfileDiff(
    { genParams: BASE_GEN, prompt: 'old', negativePrompt: 'neg', system: BASE_SYS },
    liveJobProfile,
    savedFieldsOf(liveJobProfile),
    CATALOG,
  )
  assert.deepEqual(liveDiff.unsupportedFields, [])
  assert.equal(liveDiff.afterGenParams.seed, null)
  assert.equal(liveDiff.afterGenParams.sampler, 'Euler')
  assert.equal(liveDiff.afterGenParams.architecture, 'anima')

  // Omitting a supported option resets workspace override back to arch default
  const resetOptionProfile = imageParamsProfile(
    {
      architecture: 'sdxl',
      components: { checkpoint: 'base.safetensors' },
      loras: [],
      prompt: 'p',
      negative_prompt: '',
      width: 1024,
      height: 1024,
      steps: 25,
      cfg: 7,
      seed: '1',
      sampler: 'Euler a',
      scheduler: 'Automatic',
      cache: null,
    },
    CATALOG,
  )
  const resetDiff = computeProfileDiff(
    { genParams: { ...BASE_GEN, clip_skip: 1 }, prompt: 'p', negativePrompt: '', system: BASE_SYS },
    resetOptionProfile,
    savedFieldsOf(resetOptionProfile),
    CATALOG,
  )
  assert.equal(resetDiff.afterGenParams.clip_skip, null)
  assert.equal(resetDiff.entries.find((e) => e.field === 'clip_skip')?.after, 2)

  // Varianted architecture resolves omitted variant to default and keeps explicit variant
  const variantArch: ArchitectureInfo = {
    ...ANIMA,
    id: 'z_image',
    variants: [
      { id: 'base', label: 'Base', default_steps: 28, default_cfg: 5, default_sampler: 'Euler', defaults: { shift: 6 }, caches: [] },
      { id: 'turbo', label: 'Turbo', default_steps: 8, default_cfg: 1, default_sampler: 'Euler', defaults: { shift: 3 }, caches: [] },
    ],
  }
  const variantCatalog = { ...CATALOG, architectures: [...CATALOG.architectures, variantArch] }
  const baseImg = {
    architecture: 'z_image' as const,
    components: { diffusion_model: 'z.safetensors' },
    loras: [],
    prompt: 'p',
    negative_prompt: '',
    width: 1024,
    height: 1024,
    steps: 8,
    cfg: 1,
    seed: '1',
    sampler: 'Euler',
    scheduler: 'Simple',
    cache: null,
  }
  assert.equal(imageParamsProfile(baseImg, variantCatalog).generation.variant, 'base')
  assert.equal(imageParamsProfile({ ...baseImg, variant: 'turbo' }, variantCatalog).generation.variant, 'turbo')
})
