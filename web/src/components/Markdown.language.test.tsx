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
    expect(host.querySelector('p, h1, li')?.getAttribute('lang'), content).toBe('ja')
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
    expect(host.querySelectorAll('[lang]'), content).toHaveLength(0)
  }
  document.documentElement.lang = 'ja'
  await act(async () => root.render(<Markdown content="直骨次令" />))
  expect(host.firstElementChild?.hasAttribute('lang')).toBe(false)
  expect(host.firstElementChild?.closest('[lang]')?.getAttribute('lang')).toBe('ja')
})

it('preserves multiline inline code as one code span without hard line breaks', async () => {
  for (const content of ['中文 `alpha\nbeta`', '中文 `かな\nカナ`']) {
    await act(async () => root.render(<Markdown content={content} streaming />))
    expect(host.querySelectorAll('code'), content).toHaveLength(1)
    expect(host.querySelectorAll('br'), content).toHaveLength(0)
    expect(host.querySelector('code')?.textContent).toBe(content.slice(content.indexOf('`') + 1, -1))
    expect(host.querySelectorAll('[lang]'), content).toHaveLength(0)
    expect(host.querySelectorAll('[aria-hidden]')).toHaveLength(1)
  }
})

it('preserves a multiline link label as one accessible link', async () => {
  await act(async () => root.render(<Markdown content={'中文 [alpha\nbeta](https://example.com)'} />))
  expect(host.querySelectorAll('a')).toHaveLength(1)
  expect(host.querySelector('a')?.textContent).toBe('alpha\nbeta')
  expect(host.querySelector('a')?.getAttribute('href')).toBe('https://example.com')
  expect(host.querySelector('a')?.getAttribute('target')).toBe('_blank')
  expect(host.querySelector('a')?.getAttribute('rel')).toBe('noreferrer')
  expect(host.querySelectorAll('br')).toHaveLength(0)
  expect(host.querySelectorAll('[lang]')).toHaveLength(0)
})

it('uses prose rather than embedded URLs as the Japanese signal in formatted text', async () => {
  for (const content of [
    '**中文 https://example.com/かな**',
    '*中文 https://example.com/かな*',
    '# **中文 https://example.com/かな**',
    '- *中文 https://example.com/かな*',
    '1. **中文 mailto:かな@example.com**',
    '[中文 https://example.com/かな](https://example.com)',
    '**中文 HTTPS://example.com/かな**'
  ]) {
    await act(async () => root.render(<Markdown content={content} />))
    expect(host.querySelectorAll('[lang]'), content).toHaveLength(0)
  }
  for (const content of [
    '**https://example.com/かな 日本語です**',
    '*mailto:かな@example.com 日本語です*',
    '[https://example.com/かな 日本語です](https://example.com)'
  ]) {
    await act(async () => root.render(<Markdown content={content} />))
    expect(host.querySelector('p')?.getAttribute('lang'), content).toBe('ja')
  }
})

it('preserves inherited language for Han-only lines in a mixed paragraph', async () => {
  for (const lang of ['en', 'zh-CN', 'zh-Hant', 'ja']) {
    document.documentElement.lang = lang
    for (const content of ['中文直骨次令\n日本語です', '**中文直骨次令\n日本語です**', '*中文直骨次令\n日本語です*']) {
      await act(async () => root.render(<Markdown content={content} streaming />))
      expect(host.querySelectorAll('p')).toHaveLength(1)
      expect(host.querySelector('p')?.hasAttribute('lang')).toBe(false)
      const walker = document.createTreeWalker(host, NodeFilter.SHOW_TEXT)
      const languages = new Map<string, string | undefined>()
      while (walker.nextNode()) {
        const node = walker.currentNode
        languages.set(node.textContent ?? '', node.parentElement?.closest('[lang]')?.getAttribute('lang') ?? undefined)
      }
      expect(languages.get('中文直骨次令'), content).toBe(lang)
      expect(languages.get('日本語です'), content).toBe('ja')
      expect(host.querySelectorAll('br')).toHaveLength(1)
      expect(host.querySelectorAll('[aria-hidden]')).toHaveLength(1)
      expect(host.textContent).toBe('中文直骨次令日本語です')
    }
  }
})

it('keeps Han-only blocks and list items in their inherited language within mixed messages', async () => {
  for (const lang of ['en', 'zh-CN', 'zh-Hant', 'ja']) {
    document.documentElement.lang = lang
    await act(async () =>
      root.render(
        <Markdown
          content={
            '中文直骨次令\n\n日本語です\n\n# 中文\n\n# 日本語です\n\n- 中文\n- 日本語です\n\n1. 中文\n2. 日本語です\n\n中文 `かな`\n\n```\nかな\n```'
          }
          streaming
          highlightTerms={['日本語']}
        />
      )
    )
    expect(host.firstElementChild?.hasAttribute('lang')).toBe(false)
    const blocks = host.querySelectorAll('p, h1, li, pre')
    expect(blocks).toHaveLength(10)
    for (const [index, block] of Array.from(blocks).entries()) {
      const japanese = [1, 3, 5, 7].includes(index)
      expect(block.closest('[lang]')?.getAttribute('lang'), block.textContent ?? '').toBe(japanese ? 'ja' : lang)
      expect(block.hasAttribute('lang')).toBe(japanese)
    }
    expect(host.querySelectorAll('[aria-hidden]')).toHaveLength(1)
  }
})
