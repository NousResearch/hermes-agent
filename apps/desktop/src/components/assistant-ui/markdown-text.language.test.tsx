import { cleanup, render } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { registry } from '@/contrib/registry'
import { I18nProvider } from '@/i18n'
import { TRANSCRIPT_DIRECTIVE_AREA } from '@/lib/transcript-directives'

import { MarkdownTextContent } from './markdown-text'
import { UserMessageText } from './thread/user-message-text'

vi.stubGlobal('IntersectionObserver', undefined)
afterEach(cleanup)

const reply = (text: string, isRunning = false) => (
  <I18nProvider>
    <MarkdownTextContent isRunning={isRunning} text={text} />
  </I18nProvider>
)

/** The language the text is drawn in: its nearest `lang`, as the browser resolves it ('en': the app's). */
function language(root: HTMLElement, text: string) {
  const walker = root.ownerDocument.createTreeWalker(root, NodeFilter.SHOW_TEXT)

  while (walker.nextNode()) {
    if (walker.currentNode.textContent?.includes(text)) {
      return walker.currentNode.parentElement!.closest('[lang]')?.getAttribute('lang') ?? null
    }
  }

  throw new Error(`not drawn: ${text}`)
}

const JAPANESE = '次の文章は中国語とは違います。こちらを読んでください。'

it('keeps a Chinese quote and a Korean paragraph with Hanja out of the Japanese around them', () => {
  const { container } = render(reply(`${JAPANESE}\n\n> 请直接回答\n\n한국어 骨格\n\n- これは項目です\n  - 直接说明`))

  expect(language(container, '次の文章')).toBe('ja')
  expect(language(container, 'これは項目')).toBe('ja')
  expect(language(container, '请直接回答')).toBe('en')
  expect(language(container, '骨格')).toBe('en')
  expect(language(container, '直接说明')).toBe('en')
})

it('does not take a Japanese code block as the language of the Chinese text before it', () => {
  const { container } = render(reply('直接说明\n\n```js\nconst x = "こんにちは、ありがとうございます"\n```'))

  expect(language(container, '直接说明')).toBe('en')
})

it('never changes the language of a drawn block while later blocks stream in', () => {
  const first = `## 直接说明\n\n${JAPANESE}`
  const { container, rerender } = render(reply(first, true))
  const drawn = () => [language(container, '直接说明'), language(container, '次の文章')]

  expect(drawn()).toEqual(['en', 'ja'])

  for (const later of [JAPANESE.repeat(3), '本次会议的重点变更已经整理好了。'.repeat(30)]) {
    rerender(reply(`${first}\n\n${later}`, true))
    expect(drawn()).toEqual(['en', 'ja'])
  }
})

it('reads the language of a sent message from its words, not its code', () => {
  const { container } = render(
    <I18nProvider>
      <UserMessageText text={'请直接回答 `こんにちは、ありがとう`'} />
    </I18nProvider>
  )

  expect(language(container, '请直接回答')).toBe('en')
})

it.each([
  ['a paragraph', '请直接回答<br>こちらを読んでください'],
  ['a heading', '## 请直接回答<br>こちらを読んでください'],
  ['a list item', '- 请直接回答<br>こちらを読んでください'],
  ['a table cell', '| a |\n|---|\n| 请直接回答<br>こちらを読んでください |']
])('takes each line of %s on its own', (_name, text) => {
  const { container } = render(reply(text))

  expect(container.querySelector('br')).not.toBeNull()
  expect(language(container, '请直接回答')).toBe('en')
})

it('keeps the lines of a sent message apart when the break is inside inline code', () => {
  const { container } = render(
    <I18nProvider>
      <UserMessageText text={'请直接回答 `one\ntwo` こちらを読んでください'} />
    </I18nProvider>
  )

  expect(language(container, '请直接回答')).toBe('en')
})

it('gives each paragraph around a card its own language', () => {
  const dispose = registry.register({
    area: TRANSCRIPT_DIRECTIVE_AREA,
    data: { name: 'card', render: () => <div>card</div> },
    id: 'test.card'
  })

  const { container } = render(reply('请直接回答 ::card こちらを読んでください'))

  expect(container.textContent).toContain('card')
  expect(language(container, '请直接回答')).toBe('en')
  expect(language(container, 'こちらを')).toBe('ja')
  dispose()
})
