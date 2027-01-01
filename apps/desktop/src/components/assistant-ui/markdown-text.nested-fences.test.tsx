import { act, cleanup, fireEvent, render, within } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { MarkdownTextContent } from './markdown-text'

afterEach(cleanup)

// Documents whose own code blocks use the document's fence, written with ``` and no outer fence.
const BASH = '# My Tool\n\n```bash\nnpm install my-tool\n```\n\n## Usage\n\nRun it.\n'
const TWO = `${BASH}\n\`\`\`python\nimport tool\n\`\`\`\n`
const MIXED = `${BASH}\n\`\`\`\nsrc/\n\`\`\`\n\n\`\`\`python\nimport tool\n\`\`\`\n\nMIT\n`

const REPLIES: [name: string, reply: string, document: string][] = [
  ['one inner block', `Before.\n\n\`\`\`markdown\n${BASH}\`\`\`\n\nAfter.`, BASH],
  ['two inner blocks', `Before.\n\n\`\`\`md\n${TWO}\`\`\`\n\nAfter.`, TWO],
  ['an unlabeled block between labeled ones', `Before.\n\n\`\`\`markdown\n${MIXED}\`\`\`\n\nAfter.`, MIXED],
  [
    'an ordinary block after the document',
    `Before.\n\n\`\`\`markdown\n${BASH}\`\`\`\n\nAfter.\n\n\`\`\`sh\nmake\n\`\`\``,
    BASH
  ]
]

it.each(REPLIES)('a markdown document with %s is one box whose Copy returns all of it', async (_name, reply, body) => {
  const writeText = vi.fn<Clipboard['writeText']>().mockResolvedValue(undefined)
  vi.stubGlobal('navigator', Object.create(navigator, { clipboard: { value: { writeText } } }))

  try {
    const { container } = render(<MarkdownTextContent isRunning={false} text={reply} />)
    const card = container.querySelector<HTMLElement>('[data-slot="code-card"]')

    expect(Array.from(container.querySelectorAll('p, h1, h2'), node => node.textContent)).toEqual(['Before.', 'After.'])

    await act(async () => {
      fireEvent.click(within(card!).getByRole('button', { name: 'Copy code' }))
    })
    expect(writeText).toHaveBeenCalledExactlyOnceWith(body)
  } finally {
    vi.unstubAllGlobals()
  }
})

it('a streaming document never leaves its box, and the next chat line never enters it', () => {
  const reply = `\`\`\`markdown\n${TWO}\`\`\`\n\nAfter.`
  const { container, rerender } = render(<MarkdownTextContent isRunning text="" />)

  for (let end = 1; end <= reply.length; end += 1) {
    rerender(<MarkdownTextContent isRunning text={reply.slice(0, end)} />)
    expect(container.querySelector('h1, h2')).toBeNull()
    expect(container.querySelectorAll('[data-slot="code-card"]').length).toBeLessThanOrEqual(1)
  }

  expect(Array.from(container.querySelectorAll('p'), node => node.textContent)).toEqual(['After.'])
})
