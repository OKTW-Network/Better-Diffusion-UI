import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { applySuggestion, currentToken, suggest, type PromptAssistSettings } from '../src/lib/promptAssist.ts'

const allOn: PromptAssistSettings = {
  sources: { quality: true, general: true, artist: true, copyright: true, character: true, meta: true },
  autoSpaceAfterComma: true,
}

describe('prompt autocomplete', () => {
  it('finds the tag around the cursor between commas', () => {
    assert.deepEqual(currentToken('1girl, long ha', 14), { start: 7, end: 14, query: 'long ha' })
    assert.deepEqual(currentToken('a,\n  blu eyes, x', 8), { start: 5, end: 13, query: 'blu' })
    assert.deepEqual(currentToken('miku (cos', 9), { start: 0, end: 9, query: 'miku (cos' })
  })

  it('replaces the whole token and adds a comma only when none follows', () => {
    const tag = { name: 'long_hair', category: 'general' as const }
    assert.deepEqual(applySuggestion('1girl, lo', 9, tag, true), { start: 7, end: 9, insert: 'long hair, ' })
    assert.deepEqual(applySuggestion('lo hai, x', 2, tag, false), { start: 0, end: 6, insert: 'long hair' })
    assert.deepEqual(applySuggestion('lo', 2, { name: 'score_9', category: 'quality' }, false), {
      start: 0,
      end: 2,
      insert: 'score_9,',
    })
  })

  it('ranks prefix matches before substring matches and honors disabled sources', () => {
    const danbooru = [
      { name: 'blonde_hair', category: 'general' as const, count: 9 },
      { name: 'hair_ornament', category: 'general' as const, count: 5 },
      { name: 'hairu', category: 'artist' as const, count: 1 },
    ]
    assert.deepEqual(
      suggest('hair', allOn, danbooru).map((t) => t.name),
      ['hair_ornament', 'hairu', 'blonde_hair'],
    )
    const noArtist = { ...allOn, sources: { ...allOn.sources, artist: false } }
    assert.deepEqual(
      suggest('hair', noArtist, danbooru).map((t) => t.name),
      ['hair_ornament', 'blonde_hair'],
    )
    assert.deepEqual(suggest('best q', allOn, []).map((t) => t.name), ['best quality'])
    const highres = [{ name: 'highres', category: 'meta' as const, count: 9 }]
    assert.deepEqual(suggest('highr', allOn, highres), [{ name: 'highres', category: 'quality' }])
    const noQuality = { ...allOn, sources: { ...allOn.sources, quality: false } }
    assert.deepEqual(suggest('highr', noQuality, highres), highres)
  })

  it('caps combined prefix and substring results at limit across repeated queries', () => {
    const danbooru = [
      { name: 'blue_hair', category: 'general' as const, count: 100 },
      { name: 'very_aesthetic_sky', category: 'general' as const, count: 80 },
      { name: 'aesthetic_bg', category: 'general' as const, count: 60 },
      { name: 'aesthetic_girl', category: 'general' as const, count: 40 },
    ]
    // 'aesthetic' matches quality ('aesthetic', 'very aesthetic') plus danbooru prefix & substring
    assert.deepEqual(
      suggest('aesthetic', allOn, danbooru, 3).map((t) => t.name),
      ['aesthetic', 'aesthetic_bg', 'aesthetic_girl'],
    )
    assert.deepEqual(
      suggest('blue', allOn, danbooru, 3).map((t) => t.name),
      ['blue_hair'],
    )
  })
})
