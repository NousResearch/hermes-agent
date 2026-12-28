import { expect, it } from 'vitest'

import { bareUrlChar } from './url-boundary'

const firstUrl = (text: string) => new RegExp(`https?://${bareUrlChar('\\s<')}+`).exec(text)?.[0]

it.each([
  ['https://github.com/o/r/pull/12。请看下一个', 'https://github.com/o/r/pull/12'],
  ['https://example.com/a、次へ', 'https://example.com/a'],
  ['https://example.com/a（新版）', 'https://example.com/a'],
  ['https://example.com/a」と', 'https://example.com/a'],
  ['https://example.com/a…然后', 'https://example.com/a'],
  ['https://example.com/a——然后', 'https://example.com/a'],
  ['https://example.com/a”然后', 'https://example.com/a'],
  ['https://example.com/a’ and', 'https://example.com/a']
])('ends the link in %j at the prose mark', (text, url) => {
  expect(firstUrl(text)).toBe(url)
})

it.each([
  'https://zh.wikipedia.org/wiki/人工智能',
  'https://ja.wikipedia.org/wiki/スーパーマリオ',
  'https://例え.jp/案内?q=検索#見出し',
  'https://ko.wikipedia.org/wiki/서울',
  'https://de.wikipedia.org/wiki/Köln',
  'https://en.wikipedia.org/wiki/Tower_(Paris)',
  'https://en.wikipedia.org/wiki/2019–20_season',
  'https://example.com/rates—what-next',
  'https://example.com/wiki/O’Brien',
  'https://example.com/wiki/L‘Été”x'
])('keeps %j whole', url => {
  expect(firstUrl(`${url} next`)).toBe(url)
})
