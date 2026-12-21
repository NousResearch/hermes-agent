import { describe, expect, it } from 'vitest'

import { sanitizeTextForSpeech } from './speech-text'
import { replySentences } from './voice-live-reply'

const streaming = { final: false, sealed: false }
const sealed = { final: true, sealed: true }

// Every way a paragraph can end: ASCII and full-width stops, a closing quote or bracket, nothing, an emoji.
const ENDINGS = ['.', '。', '。」', '」', ')', '', ' 😀']
const BODIES = ['Paragraph one says hello', '北京今天晴', '- first item\n- second item', 'Il pleut à Paris']

/** Every reply of `count` paragraphs over the ending set (bodies rotate per paragraph). */
function replies(count: number): string[][] {
  if (count === 0) {
    return [[]]
  }

  return replies(count - 1).flatMap(prefix =>
    ENDINGS.map(ending => [...prefix, `${BODIES[(prefix.length + count) % BODIES.length]} ${prefix.length}${ending}`])
  )
}

const corpus = [1, 2, 3, 4].flatMap(replies)

const spoken = (paragraphs: string[], state: typeof sealed) =>
  replySentences(paragraphs.join('\n\n'), state).join(' ')

describe('replySentences', () => {
  it('keeps file paths for a voice profile that opts out of pruning', () => {
    expect(replySentences('Check `~/my_project/config.yaml` first.', sealed, { prune_identifiers: false })).toEqual([
      'Check ~/my_project/config.yaml first.'
    ])
  })

  it('keeps every complete full-width paragraph of a CJK reply, not only the last', () => {
    expect(replySentences('北京今天晴。\n\n上海今天有雨。', sealed)).toEqual(['北京今天晴。', '上海今天有雨。'])
  })

  it('speaks a finished CJK paragraph while the next one is still streaming', () => {
    expect(replySentences('北京今天晴！\n\n上海今天', streaming)).toEqual(['北京今天晴！'])
  })

  it('keeps a quoted paragraph followed by another', () => {
    expect(replySentences('「北京今天晴。」\n\n上海今天有雨。', sealed)).toEqual(['「北京今天晴。」', '上海今天有雨。'])
  })

  it('a paragraph break ends a sentence: every paragraph before the last is spoken while streaming', () => {
    for (const paragraphs of corpus) {
      const said = spoken(paragraphs, streaming)

      for (const paragraph of paragraphs.slice(0, -1)) {
        expect(said, JSON.stringify(paragraphs)).toContain(sanitizeTextForSpeech(paragraph))
      }
    }
  })

  it('a sealed reply loses nothing', () => {
    for (const paragraphs of corpus) {
      const whole = paragraphs.map(paragraph => sanitizeTextForSpeech(paragraph)).filter(Boolean).join(' ')

      expect(spoken(paragraphs, sealed), JSON.stringify(paragraphs)).toBe(whole)
    }
  })

  it('holds the trailing paragraph back while it streams mid-sentence', () => {
    expect(replySentences('Madrid is cool.\n\nParis is', streaming)).toEqual(['Madrid is cool.'])
  })
})
