import { act, cleanup, fireEvent, render, within } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { MarkdownTextContent } from './markdown-text'

afterEach(cleanup)

const SENTENCES =
  'The quarterly report shows steady growth.\nRegional performance beat expectations.\nRetention improved again.\n'

const MESSAGE_DRAFT = 'It comes down to 2 things.\n\n*1. First*\n- **Cut** the dose.\n- Stop the other one.\n'

// Reported bodies (#77253) that main turned back into paragraphs and lists.
const CLOSED: [info: string, body: string][] = [
  ['', SENTENCES],
  ['text', SENTENCES],
  ['text title=draft.txt', SENTENCES],
  ['', MESSAGE_DRAFT],
  ['markdown', MESSAGE_DRAFT],
  ['yaml', 'providers:\n- name: deepseek\n- name: openai\n'],
  ['gdscript', SENTENCES],
  ['prompt', '1. 这是一个较长的中文提示词。\n2. 第二行继续描述。\n3. 第三行保持原样。\n'],
  ['diff', '- Logs: a limited time, then deleted.\n+- **Backups**: kept 30 days.\n'],
  ['py', '# so a second ``run start`` waits\n']
]

it.each(CLOSED)('a closed ```%s fence is a code card whose Copy returns the body (%#)', async (info, body) => {
  const writeText = vi.fn<Clipboard['writeText']>().mockResolvedValue(undefined)
  vi.stubGlobal('navigator', Object.create(navigator, { clipboard: { value: { writeText } } }))

  try {
    const text = `Before.\n\n\`\`\`${info}\n${body}\`\`\`\n\nAfter.`
    const { container } = render(<MarkdownTextContent isRunning={false} text={text} />)
    const card = container.querySelector<HTMLElement>('[data-slot="code-card"]')

    expect(card).not.toBeNull()
    expect(Array.from(container.querySelectorAll('p'), p => p.textContent)).toEqual(['Before.', 'After.'])

    await act(async () => {
      fireEvent.click(within(card!).getByRole('button', { name: 'Copy code' }))
    })
    expect(writeText).toHaveBeenCalledExactlyOnceWith(body)
  } finally {
    vi.unstubAllGlobals()
  }
})

it.each(['src/app.ts', '{python}', 'python:main.py', 'main.py', '{r}', 'ts{1,3}'])(
  'a closed fence with info %s keeps its body and leaves the next paragraph and fence separate',
  async info => {
    const body = 'run("@url:https://example.com/demo");\n'
    const writeText = vi.fn<Clipboard['writeText']>().mockResolvedValue(undefined)
    vi.stubGlobal('navigator', Object.create(navigator, { clipboard: { value: { writeText } } }))

    try {
      const text = `\`\`\`${info}\n${body}\`\`\`\n\nBetween.\n\n\`\`\`\nsecond listing\n\`\`\``
      const { container } = render(<MarkdownTextContent isRunning={false} text={text} />)
      const cards = container.querySelectorAll<HTMLElement>('[data-slot="code-card"]')

      expect(cards).toHaveLength(2)
      expect(cards[0].querySelector('code')?.textContent).toBe(body)
      expect(Array.from(container.querySelectorAll('p'), p => p.textContent)).toEqual(['Between.'])
      expect(cards[1].querySelector('code')?.textContent).toBe('second listing\n')
      await act(async () => {
        fireEvent.click(within(cards[0]).getByRole('button', { name: 'Copy code' }))
      })
      expect(writeText).toHaveBeenCalledExactlyOnceWith('run("https://example.com/demo");\n')
    } finally {
      vi.unstubAllGlobals()
    }
  }
)

it('a labeled listing is a card while it streams', () => {
  const { container } = render(<MarkdownTextContent isRunning text={'```src/app.ts\nconst a = 1\n'} />)

  expect(container.querySelector('[data-slot="code-card"] code')?.textContent).toContain('const a = 1')
  expect(container.textContent).not.toContain('src/app.ts')
})

it('rescues a web address on a malformed fence opener as a link', () => {
  const url = 'https://example.com/demo'
  const text = `\`\`\`${url}\n\nThis stays prose.\n\`\`\``
  const { container } = render(<MarkdownTextContent isRunning={false} text={text} />)

  expect(container.querySelector('a')?.getAttribute('href')).toBe(url)
  expect(Array.from(container.querySelectorAll('p'), p => p.textContent)).toEqual([url, 'This stays prose.'])
  expect(container.querySelector('[data-slot="code-card"]')).toBeNull()
})

it('an open fence is a card while it streams, and its prose is rescued only if it never closes', () => {
  const text = `\`\`\`js\n1 + 1\n\`\`\`\n\n\`\`\`text\n${MESSAGE_DRAFT}${SENTENCES}`
  const { container, rerender } = render(<MarkdownTextContent isRunning text={text} />)
  const cards = () => container.querySelectorAll('[data-slot="code-card"]').length

  expect(cards()).toBe(2)

  rerender(<MarkdownTextContent isRunning={false} text={text} />)
  expect(cards()).toBe(1)
  expect(container.querySelectorAll('li')).toHaveLength(2)

  rerender(<MarkdownTextContent isRunning={false} text={`${text}\`\`\``} />)
  expect(cards()).toBe(2)
})
