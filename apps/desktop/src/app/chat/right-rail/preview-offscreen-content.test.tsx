import { act, cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { MarkdownPreview, PreviewSelectAllScroller } from './preview-file'

// A rendered note beside the chat used to hold one element per code token and over a hundred per
// equation for the whole file, and every key typed in the composer paid for them (#167992).
const NOTE = ['```typescript', 'const offscreen: number = 42', '```', '', 'The flow $\\alpha_7 + 1$ is bounded.'].join(
  '\n'
)

const observers: { notify: IntersectionObserverCallback; root: unknown; targets: Set<Element> }[] = []

class ManualIntersectionObserver {
  private readonly entry: (typeof observers)[number]

  constructor(notify: IntersectionObserverCallback, options?: IntersectionObserverInit) {
    this.entry = { notify, root: options?.root, targets: new Set() }
    observers.push(this.entry)
  }

  observe = (target: Element) => void this.entry.targets.add(target)
  unobserve = (target: Element) => void this.entry.targets.delete(target)
  disconnect = () => this.entry.targets.clear()
  takeRecords = () => []
}

const scrollEverythingIntoView = () =>
  act(() => {
    for (const { notify, targets } of observers) {
      notify(
        [...targets].map(target => ({ isIntersecting: true, target }) as unknown as IntersectionObserverEntry),
        {} as IntersectionObserver
      )
    }
  })

beforeEach(() => {
  observers.length = 0
  vi.stubGlobal('IntersectionObserver', ManualIntersectionObserver)
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

it('keeps far-off code and equations as readable text until the reader comes near', async () => {
  const { container } = render(
    <PreviewSelectAllScroller className="">
      <MarkdownPreview text={NOTE} />
    </PreviewSelectAllScroller>
  )

  await waitFor(() => expect(container.textContent).toContain('const offscreen: number = 42'))
  expect(container.textContent).toContain('\\alpha_7 + 1')
  expect(container.querySelector('.katex-html')).toBeNull()

  // Watched from the preview's own scroller, or the lead distance is clipped away by its overflow.
  const watching = observers.filter(({ targets }) => targets.size > 0)
  expect(watching.flatMap(({ targets }) => [...targets])).toHaveLength(2)
  expect(watching.every(({ root }) => root === container.firstElementChild)).toBe(true)

  scrollEverythingIntoView()

  await waitFor(() => expect(container.querySelector('[data-testid="shiki-container"]')).not.toBeNull())
  expect(container.querySelector('.katex .katex-html')).not.toBeNull()
  expect(container.textContent).toContain('const offscreen: number = 42')
})
