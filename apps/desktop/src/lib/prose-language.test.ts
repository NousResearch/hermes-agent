import { createElement } from 'react'
import { expect, it } from 'vitest'

import { proseLanguage } from './prose-language'

it('marks Japanese prose by its own kana', () => {
  expect(proseLanguage('次の会議の直前資料をまとめる')).toBe('ja')
  expect(proseLanguage(['骨組みは', createElement('strong', { key: 0 }, '直接'), '見えます'])).toBe('ja')
})

it('leaves text that kana does not settle to the app language and the system', () => {
  for (const text of [
    '注意事項',
    '整理下次会议的重点',
    '繁體中文直骨',
    'Release checklist',
    '',
    '本次会议的重点变更已经整理好了，日文原文是「ありがとう」',
    '请直接回答\nこの文章を日本語に訳してください',
    '「ありがとうございます」는 感謝의 표현입니다',
    '直接结论 https://example.com/ひらがなのページ'
  ]) {
    expect(proseLanguage(text), text).toBeUndefined()
  }

  expect(proseLanguage(['直接结论', createElement('code', { key: 0 }, 'ひらがな')])).toBeUndefined()
})
