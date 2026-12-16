import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import {
  applySuggestion,
  currentToken,
  suggest,
  tidyPrompt,
  type PromptAssistSettings,
} from '../src/lib/promptAssist.ts'

const allOn: PromptAssistSettings = {
  sources: { quality: true, general: true, artist: true, copyright: true, character: true, meta: true },
  autoSpaceAfterComma: true,
  removeTrailingComma: true,
  removeExtraSpaces: true,
}

function accept(text: string, cursor: number, name = 'long_hair') {
  const r = applySuggestion(text, cursor, { name, category: 'general' }, true, false)
  return text.slice(0, r.start) + r.insert + text.slice(r.end)
}

describe('prompt autocomplete', () => {
  it('finds the tag around the cursor between commas', () => {
    assert.deepEqual(currentToken('1girl, long ha', 14), { start: 7, end: 14, query: 'long ha' })
    assert.deepEqual(currentToken('a,\n  blu eyes, x', 8), { start: 5, end: 13, query: 'blu' })
    assert.deepEqual(currentToken('miku (cos', 9), { start: 0, end: 9, query: 'miku (cos' })
  })

  it('replaces the whole token and adds a comma only when none follows', () => {
    const tag = { name: 'long_hair', category: 'general' as const }
    assert.deepEqual(applySuggestion('1girl, lo', 9, tag, true, false), { start: 7, end: 9, insert: 'long hair, ' })
    assert.deepEqual(applySuggestion('lo hai, x', 2, tag, false, false), { start: 0, end: 6, insert: 'long hair' })
    assert.deepEqual(applySuggestion('lo', 2, { name: 'score_9', category: 'quality' }, false, false), {
      start: 0,
      end: 2,
      insert: 'score_9,',
    })
  })

  it('escapes brackets in tags only under A1111 prompt syntax', () => {
    const tag = { name: 'artoria_pendragon_(fate)', category: 'character' as const }
    assert.equal(applySuggestion('arto', 4, tag, false, true).insert, 'artoria pendragon \\(fate\\),')
    assert.equal(applySuggestion('arto', 4, tag, false, false).insert, 'artoria pendragon (fate),')
    const slash = { name: 'a\\(b)', category: 'general' as const }
    assert.equal(applySuggestion('a', 1, slash, false, true).insert, 'a\\\\\\(b\\),')
  })

  it('keeps text after the cursor that is not part of the accepted tag', () => {
    assert.equal(accept('1girl, loblue eyes, x', 9), '1girl, long hair, blue eyes, x')
    assert.equal(accept('lo blue eyes, x', 2), 'long hair, blue eyes, x')
    assert.equal(accept('long hair, x', 2), 'long hair, x')
    assert.equal(accept('(1girl, lo:1.2)', 10), '(1girl, long hair:1.2)')
    assert.equal(accept('focsolo, x', 3, 'solo_focus'), 'solo focus, solo, x')
    assert.equal(accept('blue eyblue, x', 7, 'blue_eyes'), 'blue eyes, blue, x')
    assert.equal(accept('(1girl, saber), x', 13, 'saber_(fate)'), '(1girl, saber (fate)), x')
  })

  it('tidies only what the settings ask for', () => {
    const text = ' a ,  b  c\n  d , ,\n'
    const commaOnly = { ...allOn, removeExtraSpaces: false }
    const spacesOnly = { ...allOn, removeTrailingComma: false }
    assert.equal(tidyPrompt(text, allOn), 'a, b c\nd')
    assert.equal(tidyPrompt(text, commaOnly), ' a ,  b  c\n  d')
    assert.equal(tidyPrompt(text, spacesOnly), 'a, b c\nd,,')
    assert.equal(tidyPrompt('a ', commaOnly), 'a ')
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
