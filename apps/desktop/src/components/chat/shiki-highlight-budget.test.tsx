import { cleanup, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const highlightDualTokens = vi.hoisted(() => vi.fn(() => ({ tokens: [] })))

vi.mock('./shiki-block', () => ({
  default: ({ code }: { code: string }) => <pre data-testid="highlighted">{code}</pre>
}))
vi.mock('./highlight-engine', () => ({ highlightDualTokens }))

import { WrappedSource } from '@/app/chat/right-rail/preview-wrapped-source'

import { SOURCE_VIEW_THEME } from './shiki-config'
import { LazyShiki, ViewportShiki } from './shiki-highlighter'

// One generated line, as in a dashboard with its data embedded (#181660).
const LONG_LINE = `const D = [${'{"id":1},'.repeat(20_000)}];`
const SHORT = 'const a = 1'

const wrapped = (text: string) => (
  <WrappedSource language="markdown" renderGutterCell={line => line} text={text} theme={SOURCE_VIEW_THEME} />
)

beforeEach(() => vi.stubGlobal('IntersectionObserver', undefined))

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  highlightDualTokens.mockClear()
})

describe('the file preview leaves text over the highlight budget plain', () => {
  it.each([
    ['source view', LazyShiki],
    ['Markdown fence', ViewportShiki]
  ])('%s', async (_name, Highlighter) => {
    render(<Highlighter code={SHORT} language="javascript" />)
    expect((await screen.findByTestId('highlighted')).textContent).toBe(SHORT)
    cleanup()

    const { container } = render(<Highlighter code={LONG_LINE} language="javascript" />)
    await new Promise(resolve => setTimeout(resolve, 50))
    expect(screen.queryByTestId('highlighted')).toBeNull()
    expect(container.querySelector('pre.shiki')?.textContent).toBe(LONG_LINE)
  })

  it('wrapped source', async () => {
    render(wrapped(SHORT))
    await waitFor(() => expect(highlightDualTokens).toHaveBeenCalledTimes(1))
    cleanup()
    highlightDualTokens.mockClear()

    const { container } = render(wrapped(LONG_LINE))
    await new Promise(resolve => setTimeout(resolve, 50))
    expect(highlightDualTokens).not.toHaveBeenCalled()
    expect(container.querySelector('pre.shiki')?.textContent).toBe(LONG_LINE)
  })
})
