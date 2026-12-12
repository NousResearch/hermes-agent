import { describe, expect, it } from 'vitest'

import { replySentences } from './voice-live-reply'

const streaming = { final: false, sealed: false }

describe('replySentences', () => {
  it('keeps every complete full-width paragraph of a CJK reply, not only the last', () => {
    expect(replySentences('北京今天晴。\n\n上海今天有雨。', { final: true, sealed: true })).toEqual([
      '北京今天晴。',
      '上海今天有雨。'
    ])
  })

  it('speaks a finished CJK paragraph while the next one is still streaming', () => {
    expect(replySentences('北京今天晴！\n\n上海今天', streaming)).toEqual(['北京今天晴！'])
  })
})
