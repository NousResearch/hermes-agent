import type { SyntaxHighlighterProps } from '@assistant-ui/react-streamdown'
import { act, cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

/**
 * HADESK-348: a transcript used to import the Shiki chunk and tokenize every
 * fenced code block the moment its message mounted. The block now stays plain
 * until it approaches the viewport. `codeToHtml` is the highlighter call we
 * gate, so the mock counts it directly.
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

import { highlightCache } from '@/components/chat/shiki-highlight-cache'

import { SyntaxHighlighter } from './shiki-highlighter'

const CODE = 'const answer: number = 42\nconsole.log(answer)\n'

const COMPONENTS: SyntaxHighlighterProps['components'] = {
  Code: ({ node: _node, ...props }) => <code {...props} />,
  Pre: ({ node: _node, ...props }) => <pre {...props} />
}

/** The real (inert) observer from vitest.setup.ts, restored after each case. */
const realIntersectionObserver = globalThis.IntersectionObserver

class RecordingIntersectionObserver {
  readonly root = null
  readonly rootMargin = '0px'
  readonly thresholds = [0]
  readonly targets = new Set<Element>()

  constructor(readonly callback: IntersectionObserverCallback) {
    observers.push(this)
  }

  observe(target: Element): void {
    this.targets.add(target)
  }

  unobserve(target: Element): void {
    this.targets.delete(target)
  }

  disconnect(): void {
    this.targets.clear()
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

/** Put every measured element far below the 768px jsdom viewport. */
function stubOffScreen(): void {
  vi.spyOn(Element.prototype, 'getBoundingClientRect').mockReturnValue({
    bottom: 5000,
    height: 240,
    left: 0,
    right: 600,
    top: 4760,
    width: 600,
    x: 0,
    y: 4760,
    toJSON: () => ({})
  } as DOMRect)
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
  globalThis.IntersectionObserver =
    RecordingIntersectionObserver as unknown as typeof IntersectionObserver
})

afterEach(() => {
  cleanup()
  globalThis.IntersectionObserver = realIntersectionObserver
  vi.restoreAllMocks()
})

describe('viewport-gated code highlighting (HADESK-348)', () => {
  it('keeps an off-screen fence plain, with the highlighted geometry, until it intersects', async () => {
    stubOffScreen()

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

  it('latches after the first intersection and never reverts on scroll-away', async () => {
    stubOffScreen()

    render(<SyntaxHighlighter code={CODE} components={COMPONENTS} language="typescript" />)
    deliverIntersection(true)
    await screen.findByTestId('shiki-container')

    deliverIntersection(false)
    await act(() => pause(50))

    expect(screen.queryByTestId('shiki-container')).not.toBeNull()
    expect(codeToHtml).toHaveBeenCalledTimes(1)
  })

  it('highlights at once when the fence is already on screen', async () => {
    // jsdom reports zero-sized boxes, which is exactly the "already visible /
    // no layout to wait for" path.
    render(<SyntaxHighlighter code={CODE} components={COMPONENTS} language="typescript" />)

    await screen.findByTestId('shiki-container')
    expect(codeToHtml).toHaveBeenCalledTimes(1)
  })

  it('falls back to immediate highlighting when IntersectionObserver is unavailable', async () => {
    globalThis.IntersectionObserver = undefined as unknown as typeof IntersectionObserver
    stubOffScreen()

    render(<SyntaxHighlighter code={CODE} components={COMPONENTS} language="typescript" />)

    await screen.findByTestId('shiki-container')
    expect(codeToHtml).toHaveBeenCalledTimes(1)
  })

  it('shares one IntersectionObserver across many off-screen fences', () => {
    stubOffScreen()

    render(
      <>
        {['one', 'two', 'three'].map(name => (
          <SyntaxHighlighter
            code={`const ${name} = 1\n`}
            components={COMPONENTS}
            key={name}
            language="typescript"
          />
        ))}
      </>
    )

    expect(observers).toHaveLength(1)
    expect(observers[0].targets.size).toBe(3)
    expect(codeToHtml).not.toHaveBeenCalled()
  })

  it('keeps a streaming fence on the plain path with no observer or highlighter', () => {
    render(<SyntaxHighlighter code={CODE} components={COMPONENTS} defer language="typescript" />)

    expect(screen.queryByTestId('shiki-container')).toBeNull()
    expect(document.querySelector('pre > code')?.textContent).toBe(CODE)
    expect(observers).toHaveLength(0)
    expect(codeToHtml).not.toHaveBeenCalled()
  })
})
