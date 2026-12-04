import type { SyntaxHighlighterProps } from '@assistant-ui/react-streamdown'
import { act, cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

/**
 * HADESK-348: a transcript used to import the Shiki chunk and tokenize every
 * fenced code block the moment its message mounted. The block now stays plain
 * until it approaches the visible part of the transcript. `codeToHtml` is the
 * highlighter call we gate, so the mock counts it directly.
 */
const { codeToHtml } = vi.hoisted(() => ({
  codeToHtml: vi.fn((code: string) => {
    const escaped = String(code).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')

    return `<pre class="shiki"><code>${escaped}</code></pre>`
  })
}))

vi.mock('shiki', () => ({
  bundledLanguages: { text: 'text-loader', typescript: 'typescript-loader' },
  getSingletonHighlighter: vi.fn(async () => ({
    codeToHtml: (code: string) => codeToHtml(code),
    getLoadedLanguages: () => ['text', 'typescript'],
    loadLanguage: vi.fn(async () => undefined)
  }))
}))

vi.mock('shiki/engine/oniguruma', () => ({
  createOnigurumaEngine: vi.fn(() => ({}) as never)
}))

import { highlightScope, SHIKI_COLOR_REPLACEMENTS, SHIKI_THEME } from '@/components/chat/shiki-config'
import { highlightCache, highlightCacheKey } from '@/components/chat/shiki-highlight-cache'

import { SyntaxHighlighter } from './shiki-highlighter'

const CODE = 'const answer: number = 42\nconsole.log(answer)\n'

const COMPONENTS: SyntaxHighlighterProps['components'] = {
  Code: ({ node: _node, ...props }) => <code {...props} />,
  Pre: ({ node: _node, ...props }) => <pre {...props} />
}

const CACHE_KEY = highlightCacheKey(highlightScope(SHIKI_THEME, SHIKI_COLOR_REPLACEMENTS), 'typescript', CODE)

/** The real (inert) observer from vitest.setup.ts, restored after each case. */
const realIntersectionObserver = globalThis.IntersectionObserver

class RecordingIntersectionObserver {
  readonly root: Element | null
  readonly rootMargin: string
  readonly thresholds = [0]
  readonly targets = new Set<Element>()
  readonly unobserved: Element[] = []
  disconnects = 0

  constructor(
    readonly callback: IntersectionObserverCallback,
    options?: IntersectionObserverInit
  ) {
    this.root = (options?.root as Element | null | undefined) ?? null
    this.rootMargin = options?.rootMargin ?? '0px'
    observers.push(this)
  }

  observe(target: Element): void {
    this.targets.add(target)
  }

  unobserve(target: Element): void {
    this.targets.delete(target)
    this.unobserved.push(target)
  }

  disconnect(): void {
    this.targets.clear()
    this.disconnects += 1
  }

  takeRecords(): IntersectionObserverEntry[] {
    return []
  }
}

let observers: RecordingIntersectionObserver[] = []

function deliverIntersection(isIntersecting: boolean): void {
  const observer = observers.at(-1)

  if (!observer) {
    throw new Error('no IntersectionObserver was created')
  }

  const entries = [...observer.targets].map(
    target => ({ isIntersecting, target }) as unknown as IntersectionObserverEntry
  )

  act(() => observer.callback(entries, observer as unknown as IntersectionObserver))
}

async function pause(ms = 200): Promise<void> {
  const { promise, resolve } = Promise.withResolvers<void>()
  setTimeout(resolve, ms)
  await promise
}

beforeEach(() => {
  codeToHtml.mockClear()
  highlightCache.clear()
  observers = []
  globalThis.IntersectionObserver = RecordingIntersectionObserver as unknown as typeof IntersectionObserver
})

afterEach(() => {
  cleanup()
  globalThis.IntersectionObserver = realIntersectionObserver
  vi.restoreAllMocks()
})

describe('viewport-gated code highlighting (HADESK-348)', () => {
  it('keeps a zero-rect (off-screen or hidden) fence plain until it intersects', async () => {
    // jsdom returns a zero rect for every element, exactly like a block inside
    // a hidden or `content-visibility: hidden` pane. Nothing may treat that as
    // "already visible": the block must stay plain until the observer reports
    // an intersection.
    const { container } = render(<SyntaxHighlighter code={CODE} components={COMPONENTS} language="typescript" />)

    // Same rs-root > pre.shiki > code shape and exact text as highlighted
    // markup, so swapping tokens in cannot shift layout.
    const plainCode = container.querySelector('.rs-root > pre.shiki > code')
    expect(plainCode?.textContent).toBe(CODE)
    expect(container.querySelector('[data-testid="shiki-container"]')).toBeNull()

    // Past the 120ms highlight debounce: the chunk is not even mounted.
    await act(() => pause())
    expect(codeToHtml).not.toHaveBeenCalled()
    expect(container.querySelector('[data-slot="code-card"]')).not.toBeNull()

    deliverIntersection(true)
    await screen.findByTestId('shiki-container')

    expect(codeToHtml).toHaveBeenCalledTimes(1)
    expect(screen.getByTestId('shiki-container').textContent).toContain('const answer: number = 42')
  })

  it('observes against the enclosing chat scroll container, not the window', () => {
    const { container } = render(
      <div data-slot="aui_thread-viewport">
        <SyntaxHighlighter code={CODE} components={COMPONENTS} language="typescript" />
      </div>
    )

    // A window-rooted observer clips `rootMargin` against the scroll
    // container's overflow, so the 300px prefetch never applies. Rooting the
    // observer at the container makes the margin expand the container's box.
    expect(observers).toHaveLength(1)
    expect(observers[0].root).toBe(container.querySelector('[data-slot="aui_thread-viewport"]'))
    expect(observers[0].rootMargin).toBe('300px 0px')
    expect(observers[0].targets.size).toBe(1)
  })

  it('latches after the first intersection and never reverts on scroll-away', async () => {
    render(<SyntaxHighlighter code={CODE} components={COMPONENTS} language="typescript" />)
    deliverIntersection(true)
    await screen.findByTestId('shiki-container')

    deliverIntersection(false)
    await act(() => pause(50))

    expect(screen.queryByTestId('shiki-container')).not.toBeNull()
    expect(codeToHtml).toHaveBeenCalledTimes(1)
  })

  it('unobserves and disconnects the shared observer once the block latches', async () => {
    const { unmount } = render(<SyntaxHighlighter code={CODE} components={COMPONENTS} language="typescript" />)
    const observer = observers[0]
    const target = [...observer.targets][0]

    deliverIntersection(true)
    await screen.findByTestId('shiki-container')

    expect(observer.unobserved).toContain(target)
    expect(observer.targets.size).toBe(0)
    expect(observer.disconnects).toBe(1)

    // A leaked group would keep the module-level pool alive; a re-mount must
    // allocate a fresh observer instead of reusing the disconnected one.
    unmount()
    highlightCache.clear()
    render(<SyntaxHighlighter code={CODE} components={COMPONENTS} language="typescript" />)
    expect(observers).toHaveLength(2)
  })

  it('unobserves and disconnects on unmount before any intersection', () => {
    const { unmount } = render(<SyntaxHighlighter code={CODE} components={COMPONENTS} language="typescript" />)
    const observer = observers[0]
    const target = [...observer.targets][0]

    unmount()

    expect(observer.unobserved).toContain(target)
    expect(observer.disconnects).toBe(1)
    expect(codeToHtml).not.toHaveBeenCalled()
  })

  it('paints a warm cached block synchronously, without waiting for an intersection', async () => {
    // Warm the lazily imported shiki chunk so the remount below resolves
    // React.lazy synchronously, the way a session switch in a live renderer
    // does.
    render(<SyntaxHighlighter code={CODE} components={COMPONENTS} language="typescript" />)
    deliverIntersection(true)
    await screen.findByTestId('shiki-container')
    cleanup()

    codeToHtml.mockClear()
    highlightCache.clear()
    highlightCache.set(CACHE_KEY, '<pre class="shiki"><code>from the warm cache</code></pre>')
    const observerCount = observers.length

    const { container, rerender } = render(
      <SyntaxHighlighter code={CODE} components={COMPONENTS} language="typescript" />
    )

    // No new observer, no tokenizer work, and highlighted HTML in the very
    // first commit.
    expect(observers).toHaveLength(observerCount)
    expect(codeToHtml).not.toHaveBeenCalled()
    expect(container.querySelector('[data-testid="shiki-container"]')?.textContent).toContain('from the warm cache')

    // A later LRU eviction must not swap the on-screen block back to plain.
    highlightCache.clear()
    rerender(<SyntaxHighlighter code={CODE} components={COMPONENTS} language="typescript" />)
    expect(container.querySelector('[data-testid="shiki-container"]')?.textContent).toContain('from the warm cache')
  })

  it('stays plain while defer=true, then observes once defer turns false', async () => {
    const { container, rerender } = render(
      <SyntaxHighlighter code={CODE} components={COMPONENTS} defer language="typescript" />
    )

    expect(screen.queryByTestId('shiki-container')).toBeNull()
    expect(container.querySelector('pre > code')?.textContent).toBe(CODE)
    expect(observers).toHaveLength(0)
    expect(codeToHtml).not.toHaveBeenCalled()

    rerender(<SyntaxHighlighter code={CODE} components={COMPONENTS} language="typescript" />)

    // The stream ended: the gate now applies, but nothing highlights before
    // the observer reports an intersection.
    expect(observers).toHaveLength(1)
    await act(() => pause())
    expect(screen.queryByTestId('shiki-container')).toBeNull()
    expect(codeToHtml).not.toHaveBeenCalled()

    deliverIntersection(true)
    await screen.findByTestId('shiki-container')
    expect(codeToHtml).toHaveBeenCalledTimes(1)
  })

  it('falls back to immediate highlighting when IntersectionObserver is unavailable', async () => {
    globalThis.IntersectionObserver = undefined as unknown as typeof IntersectionObserver

    render(<SyntaxHighlighter code={CODE} components={COMPONENTS} language="typescript" />)

    await screen.findByTestId('shiki-container')
    expect(codeToHtml).toHaveBeenCalledTimes(1)
  })

  it('shares one IntersectionObserver across many off-screen fences', () => {
    render(
      <>
        {['one', 'two', 'three'].map(name => (
          <SyntaxHighlighter code={`const ${name} = 1\n`} components={COMPONENTS} key={name} language="typescript" />
        ))}
      </>
    )

    expect(observers).toHaveLength(1)
    expect(observers[0].targets.size).toBe(3)
    expect(codeToHtml).not.toHaveBeenCalled()
  })
})
