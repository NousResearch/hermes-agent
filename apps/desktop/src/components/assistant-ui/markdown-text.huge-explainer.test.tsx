import { cleanup, render } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type * as MarkdownBlocks from '@/lib/markdown-blocks'

import { MarkdownTextContent } from './markdown-text'

vi.stubGlobal('IntersectionObserver', undefined)

// Text carrying this marker makes the markdown pipeline throw, so the surface
// degrades to its plain-text fallback the way a real render error does.
const THROW = 'zz-force-render-error-zz'

vi.mock('@/lib/markdown-blocks', async importOriginal => {
  const actual = await importOriginal<typeof MarkdownBlocks>()

  return {
    ...actual,
    parseMarkdownIntoBlocksCached: (...args: Parameters<typeof actual.parseMarkdownIntoBlocksCached>) => {
      if (args[0].includes(THROW)) {
        throw new RangeError('Maximum call stack size exceeded')
      }

      return actual.parseMarkdownIntoBlocksCached(...args)
    }
  }
})

// The plain-text fallback (oversized message, render error) must mask an
// ```explainer fence the way the rich surface does: never its raw body.
const SECRET = 'hunter2-example-pass'
const PROSE = 'Plain prose stays readable: token budgets and passwords are words.'

const SPEC = JSON.stringify({
  title: 'POST /login trace',
  renderer: 'trace',
  samples: [{ label: 'password', value: SECRET }],
  steps: [{ from: 'Browser', to: 'API', label: 'POST /login' }]
})

const fenced = (body: string, close = true) => `${PROSE}\n\n\`\`\`explainer\n${body}\n${close ? '```\n' : ''}`
const huge = (body: string, close = true) => `${'filler line\n'.repeat(20_000)}${fenced(body, close)}`

afterEach(cleanup)

describe('plain-text fallback masks explainer fences', () => {
  it.each([
    ['oversized, complete fence', huge(SPEC)],
    ['oversized, unterminated fence', huge(SPEC.slice(0, SPEC.indexOf(SECRET) + 6), false)],
    ['render error, complete fence', `${THROW}\n${fenced(SPEC)}`],
    ['render error, unterminated fence', `${THROW}\n${fenced(SPEC.slice(0, -4), false)}`]
  ])('%s', (_label, text) => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    const { container } = render(<MarkdownTextContent isRunning={false} text={text} />)
    const shown = container.textContent ?? ''

    expect(shown).toContain(PROSE)
    expect(shown).not.toContain(SECRET)
    expect(shown).not.toContain(SECRET.slice(0, 6))
  })

  it('keeps non-explainer fences and prose byte-for-byte', () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    const text = `${THROW}\n${PROSE}\n\n\`\`\`json\n{"password":"visible-in-json"}\n\`\`\`\n`
    const { container } = render(<MarkdownTextContent isRunning={false} text={text} />)

    // Raw fence markers only show in the plain-text fallback.
    expect(container.textContent).toContain('```json\n{"password":"visible-in-json"}\n```')
    expect(container.textContent).toContain(PROSE)
  })
})
