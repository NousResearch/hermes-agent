import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

/**
 * Perf regression guard for #95595: switching to a warm session remounts the
 * incoming transcript, and every mounted code block used to re-tokenize from
 * scratch on the main thread. The content-keyed cache must make a remount of
 * an unchanged block a cache hit — ZERO highlighter calls.
 *
 * The real highlighter is wrapped in a spy that counts `highlightToHtml`
 * invocations, which is the cost we are guarding.
 */
const { highlightToHtml } = vi.hoisted(() => ({ highlightToHtml: vi.fn() }))

vi.mock('@/components/chat/highlight-engine', async importOriginal => {
  const engine = await importOriginal<typeof HighlightEngine>()
  highlightToHtml.mockImplementation(engine.highlightToHtml)

  return { ...engine, highlightToHtml }
})

import type * as HighlightEngine from '@/components/chat/highlight-engine'
import CachedShikiBlock from '@/components/chat/shiki-block'
import { highlightCache } from '@/components/chat/shiki-highlight-cache'

const TS_BLOCK = { language: 'typescript', code: 'const answer: number = 42\n' }

async function waitForHighlighted(): Promise<void> {
  await screen.findByTestId('shiki-container', undefined, { timeout: 2_000 })
}

beforeEach(() => {
  highlightToHtml.mockClear()
  highlightCache.clear()
})

afterEach(() => {
  cleanup()
})

describe('CachedShikiBlock (warm-switch perf guard)', () => {
  it('keeps escaped code visible while a cache miss waits for highlighting', () => {
    const code = '<script>not executable</script>\nconst two = 2\n'
    const { container } = render(<CachedShikiBlock code={code} language="typescript" />)
    expect(container.querySelector('pre code')?.textContent).toBe(code)
    expect(container.querySelector('script')).toBeNull()
    expect(highlightToHtml).not.toHaveBeenCalled()
  })

  it('renders one colored .line per source line inside pre.shiki', async () => {
    const code = 'const a = 1\n<b>x</b>'
    render(<CachedShikiBlock code={code} language="typescript" />)
    await waitForHighlighted()

    const container = screen.getByTestId('shiki-container')
    const lines = container.querySelectorAll('pre.shiki > code > span.line')

    expect(lines).toHaveLength(2)
    expect(container.querySelector('pre code')?.textContent).toBe(code)
    expect(container.querySelector('b')).toBeNull()
    expect(container.innerHTML).toContain('light-dark(')
  })

  it('renders an unknown language as plain text instead of failing', async () => {
    render(<CachedShikiBlock code="anything at all" language="not-a-language" />)
    await waitForHighlighted()

    expect(screen.getByTestId('shiki-container').querySelector('pre.shiki code')?.textContent).toBe('anything at all')
  })

  it('never paints the previous code highlight after the code changes', async () => {
    const { container, rerender } = render(<CachedShikiBlock code="const first = 1" language="typescript" />)
    await waitForHighlighted()

    // Same instance, new code (a preview chunk whose file changed): until the
    // new highlight lands the block shows the new code plain, never the old one.
    rerender(<CachedShikiBlock code="let second = 2" language="typescript" />)
    expect(container.textContent).toBe('let second = 2')

    await vi.waitFor(() => expect(highlightToHtml).toHaveBeenCalledTimes(2))
    expect(screen.getByTestId('shiki-container').textContent).toBe('let second = 2')
  })

  it('highlights on first mount and reuses the cached HTML on remount', async () => {
    const { unmount } = render(<CachedShikiBlock {...TS_BLOCK} />)
    await waitForHighlighted()

    expect(highlightToHtml).toHaveBeenCalledTimes(1)
    expect(screen.getByTestId('shiki-container').textContent).toContain('const answer')

    // Warm session switch: the row unmounts and the SAME block mounts again.
    unmount()
    render(<CachedShikiBlock {...TS_BLOCK} />)
    await waitForHighlighted()

    // The guard: remounting an unchanged block must NOT re-tokenize.
    expect(highlightToHtml).toHaveBeenCalledTimes(1)
  })

  it('re-highlights a block whose code changed (cache miss)', async () => {
    const { unmount } = render(<CachedShikiBlock {...TS_BLOCK} />)
    await waitForHighlighted()

    unmount()
    render(<CachedShikiBlock code="const other = true\n" language="typescript" />)
    await waitForHighlighted()

    expect(highlightToHtml).toHaveBeenCalledTimes(2)
  })

  it('keeps blocks independent: N blocks highlight N times across two mounts', async () => {
    const { unmount } = render(
      <>
        <CachedShikiBlock {...TS_BLOCK} />
        <CachedShikiBlock code="function two(): void {}\n" language="typescript" />
      </>
    )

    await vi.waitFor(() => expect(screen.getAllByTestId('shiki-container')).toHaveLength(2))

    expect(highlightToHtml).toHaveBeenCalledTimes(2)

    unmount()
    render(
      <>
        <CachedShikiBlock {...TS_BLOCK} />
        <CachedShikiBlock code="function two(): void {}\n" language="typescript" />
      </>
    )
    await vi.waitFor(() => expect(screen.getAllByTestId('shiki-container')).toHaveLength(2))

    // Two mounts of the same two blocks: exactly two tokenizations total.
    expect(highlightToHtml).toHaveBeenCalledTimes(2)
  })

  it('does not cache a failed highlight, so a retry can succeed', async () => {
    const error = vi.spyOn(console, 'error').mockImplementation(() => undefined)

    highlightToHtml.mockImplementationOnce(() => {
      throw new Error('boom')
    })

    const { container, unmount } = render(<CachedShikiBlock {...TS_BLOCK} />)
    await vi.waitFor(() => expect(highlightToHtml).toHaveBeenCalledTimes(1))

    // The failure keeps the escaped plain block (and is NOT cached).
    expect(container.querySelector('pre code')?.textContent).toBe(TS_BLOCK.code)
    expect(screen.queryByTestId('shiki-container')).toBeNull()
    expect(error).toHaveBeenCalledTimes(1)

    unmount()
    render(<CachedShikiBlock {...TS_BLOCK} />)
    await waitForHighlighted()

    // Second mount tries the highlighter again instead of serving stale HTML.
    expect(highlightToHtml).toHaveBeenCalledTimes(2)
    error.mockRestore()
  })
})
