import { act, cleanup, render } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

// Regression coverage for #93479: a failed dynamic import of the lazily-loaded
// Shiki diff module (packaged asar/asar.unpacked path mismatch, or any other
// fetch failure) rejects the `React.lazy()` promise. React.Suspense only
// covers the *pending* state, so the rejection throws past it to the nearest
// error boundary — which in production is the whole workspace `ContribBoundary`
// — and blanks the transcript instead of degrading to the plain colored diff.
//
// The mock resolves to a component that throws the fetch error during render —
// the same way React surfaces a rejected lazy payload (a rejected import
// re-throws at render time). Do NOT throw inside the factory itself: a
// throwing factory leaves rejected promises in the vitest mocker registry,
// and under CI load one escapes as an "unhandled error during the test run"
// attributed to whichever sibling test file the worker is running (#94415).
vi.mock('./syntax-diff', () => ({
  default: () => {
    throw new Error(
      'Failed to fetch dynamically imported module: file:///Hermes.app/Contents/Resources/app.asar/dist/assets/syntax-diff-Bo0962zh.js'
    )
  }
}))

import { ErrorBoundary } from '@/components/error-boundary'

import { FileDiffPanel } from './diff-lines'

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

const DIFF = [
  'diff --git a/file.ts b/file.ts',
  '--- a/file.ts',
  '+++ b/file.ts',
  '@@ -1,2 +1,2 @@',
  ' const a = 1',
  '-const b = 2',
  '+const b = 3'
].join('\n')

const WORKSPACE_FALLBACK_TEXT = 'workspace failed to render'

// The failure surfaces only from console.error noise, not from the assertion.
function renderQuietly(node: Parameters<typeof render>[0]) {
  const spy = vi.spyOn(console, 'error').mockImplementation(() => undefined)

  try {
    return render(node)
  } finally {
    spy.mockRestore()
  }
}

it('draws a removed rule and an added ++ line as changes, and a second file’s headers as neither', () => {
  const diff = '--- a/A.md\n+++ b/A.md\n@@ -1,2 +1,2 @@\n----\n keep\n+++ new\n--- a/B.md\n+++ b/B.md\n@@ -1 +1 @@\n-x\n+y'
  const { container } = render(<FileDiffPanel diff={diff} path="A.unknown" />)

  const rows = [...container.querySelectorAll('[data-find-row]')].map(row =>
    `${row.className.includes('diff-remove') ? '-' : row.className.includes('diff-add') ? '+' : ' '}${row.textContent}`
  )

  expect(rows.slice(0, 3)).toEqual(['----', ' keep', '+++ new'])
  expect(rows.filter(row => row.includes('B.md')).every(row => row.startsWith(' '))).toBe(true)
  expect(rows.slice(-2)).toEqual(['-x', '+y'])
})

describe('FileDiffPanel survives a failed lazy syntax-diff chunk', () => {
  it('degrades to the plain colored diff instead of taking down the surrounding boundary', async () => {
    // Highlighting waits until the card is on screen, and the test setup's inert IntersectionObserver
    // (jsdom has none) never reports one: without an observer the card highlights at once, so the
    // failing chunk really mounts.
    vi.stubGlobal('IntersectionObserver', undefined)

    const { container } = renderQuietly(
      <ErrorBoundary fallback={() => <div>{WORKSPACE_FALLBACK_TEXT}</div>} label="workspace">
        <FileDiffPanel diff={DIFF} path="file.ts" />
      </ErrorBoundary>
    )

    // The rejection settles a tick after the initial Suspense-pending render
    // (which coincidentally shows the same plain text already) — give it
    // real time to propagate before asserting nothing regressed.
    await act(() => new Promise(resolve => setTimeout(resolve, 300)))

    expect(container.textContent).toContain('const a = 1')
    expect(container.textContent).toContain('const b = 2')
    expect(container.textContent).toContain('const b = 3')
    expect(container.textContent).not.toContain(WORKSPACE_FALLBACK_TEXT)
  })
})

describe('FileDiffPanel interactive lines (review comments)', () => {
  it('reports the clicked row with its new-file line number and marks commented rows', () => {
    const onLineClick = vi.fn()

    const { container } = render(
      <FileDiffPanel
        diff={DIFF}
        interactiveLines={{ commented: new Set(['new:2']), onLineClick, selectedKeys: new Set() }}
        path="file.ts"
        virtualized
      />
    )

    const added = container.querySelector('[data-review-line="new:2"]')
    const removed = container.querySelector('[data-review-line="old:2"]')

    expect(added).not.toBeNull()
    expect(removed).not.toBeNull()
    expect(added?.className).toContain('shadow-[inset_0.375rem_0_0_var(--ui-accent)]')

    added?.dispatchEvent(new MouseEvent('click', { bubbles: true }))
    expect(onLineClick).toHaveBeenCalledWith(
      expect.objectContaining({ kind: 'add', newNo: 2, text: 'const b = 3' }),
      false
    )

    removed?.dispatchEvent(new MouseEvent('click', { bubbles: true }))
    expect(onLineClick).toHaveBeenCalledWith(
      expect.objectContaining({ kind: 'remove', oldNo: 2, text: 'const b = 2' }),
      false
    )

    // Shift extends the open selection instead of starting a new one.
    added?.dispatchEvent(new MouseEvent('click', { bubbles: true, shiftKey: true }))
    expect(onLineClick).toHaveBeenLastCalledWith(expect.objectContaining({ newNo: 2 }), true)

    // Keyboard reach: rows are focusable buttons that start a comment on Enter.
    expect(added?.getAttribute('tabindex')).toBe('0')
    onLineClick.mockClear()
    added?.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'Enter' }))
    expect(onLineClick).toHaveBeenCalledWith(expect.objectContaining({ newNo: 2 }), false)
  })

  it('leaves rows inert without interactiveLines', () => {
    const { container } = render(<FileDiffPanel diff={DIFF} path="file.ts" virtualized />)

    expect(container.querySelector('[data-review-line]')).toBeNull()
  })
})
