// @vitest-environment jsdom
import { act } from 'react'
import { createRoot } from 'react-dom/client'
import { afterEach, expect, it } from 'vitest'
import { Markdown } from './Markdown'

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true })
const host = document.createElement('div')
document.body.append(host)
const root = createRoot(host)
afterEach(() => {
  act(() => root.render(null))
  document.documentElement.lang = ''
})

it('tags Japanese prose independently of UI language, but does not guess from Han, code or URLs', async () => {
  document.documentElement.lang = 'en'
  for (const content of [
    '日本語の直骨次令です',
    '# 日本語です',
    '- カタカナ',
    '**日本語です**',
    '[日本語です](https://example.com)'
  ]) {
    await act(async () => root.render(<Markdown content={content} />))
    expect(host.firstElementChild?.getAttribute('lang'), content).toBe('ja')
  }
  for (const content of [
    '简体中文直骨次令',
    '繁體中文直骨次令',
    'Latin text',
    '中文 `かな`',
    "中文\n```js\nconst x = 'かな';\n```",
    '中文 [link](https://example.com/かな)',
    '中文 https://example.com/かな'
  ]) {
    await act(async () => root.render(<Markdown content={content} />))
    expect(host.firstElementChild?.hasAttribute('lang'), content).toBe(false)
  }
  document.documentElement.lang = 'ja'
  await act(async () => root.render(<Markdown content="直骨次令" />))
  expect(host.firstElementChild?.hasAttribute('lang')).toBe(false)
  expect(host.firstElementChild?.closest('[lang]')?.getAttribute('lang')).toBe('ja')
})
