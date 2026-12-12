import { act, cleanup, fireEvent, render, within } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { detectArtifact } from '@/lib/artifact-detect'
import { preprocessMarkdown } from '@/lib/markdown-preprocess'

import { closedFences } from './closed-fence-fixtures.test-data'
import { MarkdownTextContent } from './markdown-text'

afterEach(cleanup)

const cases: { info: string; body: string; clipboard?: string }[] = [
  ...closedFences,
  { info: 'bash', body: '- **Check the installer**\nPrint $x$ and _keep_this_ literal.\n  Then run setup.\n' },
  { info: 'txt', body: 'curl @url:`https://example.com/image.png`\n', clipboard: 'curl https://example.com/image.png\n' },
  { info: 'txt', body: 'Unix line\nWindows line\r\n' },
  { info: 'md', body: '`` inside a listing  \n<thinking>literal example</thinking>\n[Preview: demo](#preview:x)\n\n' },
  { info: 'widgettag', body: '- **Do not promote this draft.**\n'.repeat(60) }
]

it.each(cases)('preserves the delimiters and info for closed $info fence %#', ({ info, body }) => {
  const eol = body.includes('\r\n') ? '\r\n' : '\n'
  const input = `~~~${info}${eol}${body}~~~`
  expect(preprocessMarkdown(input)).toBe(input)
})

it.each(cases)('copies the expected payload from the closed $info card %#', async ({ info, body, clipboard = body }) => {
  const eol = body.includes('\r\n') ? '\r\n' : '\n'
  const text = `Before.\n\n\`\`\`${info}${eol}${body}\`\`\`\n\nAfter.`
  const writeText = vi.fn<Clipboard['writeText']>().mockResolvedValue(undefined)
  const original = Object.getOwnPropertyDescriptor(navigator, 'clipboard')
  Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } })
  try {
    const { container } = render(<MarkdownTextContent isRunning={false} text={text} />)
    const card = container.querySelector<HTMLElement>('[data-slot="code-card"]')
    if (!card) {
      throw new Error('Expected the fenced block to have its own code card')
    }
    expect(container.querySelector('.katex, math, strong, em, [data-streamdown=strong], [data-streamdown=emphasis]')).toBeNull()
    expect(Array.from(container.querySelectorAll('p'), p => p.textContent)).toEqual(['Before.', 'After.'])
    await act(async () => {
      fireEvent.click(within(card).getByRole('button', { name: 'Copy code' }))
    })
    expect(writeText).toHaveBeenCalledExactlyOnceWith(clipboard)
  } finally {
    if (original) {
      Object.defineProperty(navigator, 'clipboard', original)
    } else {
      Reflect.deleteProperty(navigator, 'clipboard')
    }
  }
})

it('keeps a longer closer and nested shorter delimiters intact', () => {
  const source = ['````md', '```js', '1 + 1', '```', '`````'].join('\n')
  expect(preprocessMarkdown(source)).toBe(source)
})

it('removes fenced listings within private reasoning but not a literal reasoning tag in the answer', () => {
  const listing = '```text\n<thinking>literal example</thinking>\n```'
  const hidden = '<thinking>\n```text\nprivate draft\n```\n</thinking>'
  expect(preprocessMarkdown(`${hidden}\n${listing}`)).toBe(listing)
  expect(preprocessMarkdown('<thinking>\n```text\nprivate draft\n</thinking>Answer.')).toBe('Answer.')
})

it('rescues an unclosed bullet list only once the same message settles', () => {
  const text = '```\n- **First** step\n- **Second** step'
  const { container, rerender } = render(<MarkdownTextContent isRunning text={text} />)
  expect(container.querySelector('[data-slot="code-card"]')).not.toBeNull()
  rerender(<MarkdownTextContent isRunning={false} text={text} />)
  expect(container.querySelector('[data-slot="code-card"]')).toBeNull()
  expect(container.querySelectorAll('li')).toHaveLength(2)
})

it('keeps malformed URL openers, empty fences and stray backticks out of the rendered reply', () => {
  const text = 'Intro ``` here.\n\n```https://example.com\n- **First** step\n```\n\n```ts\n   \n```'
  const { container } = render(<MarkdownTextContent isRunning={false} text={text} />)
  expect(container.querySelector('[data-slot="code-card"]')).toBeNull()
  expect(container.textContent).not.toContain('```')
  expect(container.textContent).toContain('https://example.com')
  expect(within(container).getByRole('listitem').textContent).toBe('First step')
})

it('keeps substantial code eligible for artifacts but not bullet-list drafts', () => {
  expect(detectArtifact('python', 'print(123)\n'.repeat(60))?.kind).toBe('code')
  expect(detectArtifact('python', '- **Do not promote this draft.**\n'.repeat(60))).toBeNull()
})
