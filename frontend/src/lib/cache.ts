import type { CacheOptions } from '../api/client.ts'
import type { Locale } from '../locales/en.ts'

export type CacheMethod = CacheOptions['method']

interface CacheParam {
  key: string
  min: number
  max: number
  step: number
  labelKey: keyof Locale
  hintKey?: keyof Locale
}

export const CACHE_METHODS: Record<CacheMethod, { label: string; hintKey: keyof Locale }> = {
  taylorseer: { label: 'TaylorSeer', hintKey: 'cacheTaylorSeerDesc' },
  hicache: { label: 'HiCache', hintKey: 'cacheHiCacheDesc' },
  spectrum: { label: 'Spectrum', hintKey: 'cacheSpectrumDesc' },
  teacache: { label: 'TeaCache', hintKey: 'cacheTeaCacheDesc' },
  seacache: { label: 'SeaCache', hintKey: 'cacheSeaCacheDesc' },
  easycache: { label: 'EasyCache', hintKey: 'cacheEasyCacheDesc' },
  speckcast: { label: 'SpecKCast', hintKey: 'cacheSpecKCastDesc' },
  deepcache: { label: 'DeepCache', hintKey: 'cacheDeepCacheDesc' },
}

/** Methods with constants fitted to a model. */
export const CALIBRATED_METHODS: ReadonlySet<CacheMethod> = new Set<CacheMethod>(['teacache', 'speckcast'])

// The bounds in backend/better_diffusion_ui/schemas.py; test_frontend_contract.py parses this table line by line
export const CACHE_PARAMS: Record<CacheMethod, readonly CacheParam[]> = {
  taylorseer: [
    { key: 'interval', min: 2, max: 10, step: 1, labelKey: 'cacheInterval', hintKey: 'cacheIntervalDesc' },
    { key: 'order', min: 1, max: 3, step: 1, labelKey: 'cacheOrder', hintKey: 'cacheOrderDesc' },
    { key: 'warmup', min: 1, max: 50, step: 1, labelKey: 'cacheWarmup' },
    { key: 'tail', min: 0, max: 50, step: 1, labelKey: 'cacheTail' },
  ],
  hicache: [
    { key: 'interval', min: 2, max: 10, step: 1, labelKey: 'cacheInterval', hintKey: 'cacheIntervalDesc' },
    { key: 'order', min: 1, max: 3, step: 1, labelKey: 'cacheOrder', hintKey: 'cacheOrderDesc' },
    { key: 'sigma', min: 0.1, max: 1, step: 0.05, labelKey: 'cacheSigma', hintKey: 'cacheSigmaDesc' },
    { key: 'warmup', min: 1, max: 50, step: 1, labelKey: 'cacheWarmup' },
    { key: 'tail', min: 0, max: 50, step: 1, labelKey: 'cacheTail' },
  ],
  spectrum: [
    { key: 'window', min: 2, max: 10, step: 1, labelKey: 'cacheWindow', hintKey: 'cacheWindowDesc' },
    { key: 'flex', min: 0, max: 5, step: 0.05, labelKey: 'cacheFlex', hintKey: 'cacheFlexDesc' },
    { key: 'degree', min: 1, max: 6, step: 1, labelKey: 'cacheDegree', hintKey: 'cacheDegreeDesc' },
    { key: 'ridge', min: 0.001, max: 10, step: 0.001, labelKey: 'cacheRidge', hintKey: 'cacheRidgeDesc' },
    { key: 'blend', min: 0, max: 1, step: 0.05, labelKey: 'cacheBlend', hintKey: 'cacheBlendDesc' },
    { key: 'warmup', min: 1, max: 50, step: 1, labelKey: 'cacheWarmup' },
    { key: 'tail', min: 0, max: 50, step: 1, labelKey: 'cacheTail' },
  ],
  teacache: [
    { key: 'threshold', min: 0, max: 2, step: 0.01, labelKey: 'cacheThreshold', hintKey: 'cacheThresholdDesc' },
    { key: 'warmup', min: 1, max: 50, step: 1, labelKey: 'cacheWarmup' },
    { key: 'tail', min: 0, max: 50, step: 1, labelKey: 'cacheTail' },
  ],
  seacache: [
    { key: 'threshold', min: 0, max: 2, step: 0.01, labelKey: 'cacheThreshold', hintKey: 'cacheThresholdDesc' },
    { key: 'beta', min: 0, max: 4, step: 0.1, labelKey: 'cacheBeta', hintKey: 'cacheBetaDesc' },
    { key: 'order', min: 0, max: 1, step: 1, labelKey: 'cacheOrder', hintKey: 'cacheReuseOrderDesc' },
    { key: 'warmup', min: 1, max: 50, step: 1, labelKey: 'cacheWarmup' },
    { key: 'tail', min: 0, max: 50, step: 1, labelKey: 'cacheTail' },
  ],
  easycache: [
    { key: 'threshold', min: 0, max: 1, step: 0.005, labelKey: 'cacheThreshold', hintKey: 'cacheThresholdDesc' },
    { key: 'warmup', min: 1, max: 50, step: 1, labelKey: 'cacheWarmup' },
    { key: 'tail', min: 0, max: 50, step: 1, labelKey: 'cacheTail' },
  ],
  speckcast: [
    { key: 'threshold', min: 0, max: 2, step: 0.01, labelKey: 'cacheThreshold', hintKey: 'cacheThresholdDesc' },
    { key: 'max_skip', min: 1, max: 20, step: 1, labelKey: 'cacheMaxSkip' },
    { key: 'tau', min: 0.01, max: 1, step: 0.01, labelKey: 'cacheTau', hintKey: 'cacheTauDesc' },
    { key: 'temperature', min: 0.5, max: 5, step: 0.1, labelKey: 'cacheTemperature', hintKey: 'cacheTemperatureDesc' },
    { key: 'risk_decay', min: 0, max: 2, step: 0.05, labelKey: 'cacheRiskDecay', hintKey: 'cacheRiskDecayDesc' },
    { key: 'warmup', min: 1, max: 50, step: 1, labelKey: 'cacheWarmup' },
    { key: 'tail', min: 0, max: 50, step: 1, labelKey: 'cacheTail' },
  ],
  deepcache: [
    { key: 'interval', min: 2, max: 10, step: 1, labelKey: 'cacheInterval', hintKey: 'cacheIntervalDesc' },
    { key: 'branch', min: 0, max: 2, step: 1, labelKey: 'cacheBranch', hintKey: 'cacheBranchDesc' },
    { key: 'warmup', min: 1, max: 50, step: 1, labelKey: 'cacheWarmup' },
    { key: 'tail', min: 0, max: 50, step: 1, labelKey: 'cacheTail' },
  ],
}

/** Each parameter `cache` sets, in display order. */
export const cacheParamValues = (cache: CacheOptions) =>
  CACHE_PARAMS[cache.method].flatMap((param) => {
    const value = (cache as unknown as Record<string, number | undefined>)[param.key]
    return value === undefined ? [] : [{ ...param, value }]
  })
