// @vitest-environment jsdom
/**
 * ⌘F in a long file preview (#174650 review): SourceView and the line-numbered
 * FileDiffPanel mount only a window of rows, so a DOM-only search missed every
 * match outside it. Through the real views: matches far below the window are
 * counted, Next scrolls the window to the row and highlights it there, and the
 * line-number gutter is never matched.
 */
import { act, cleanup, render } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, describe, expect, it } from 'vitest'

import { FileDiffPanel } from '@/components/chat/diff-lines'
import { I18nProvider } from '@/i18n'
import { performScopedFind, releaseFindScope } from '@/lib/find-in-page-scope'

import { SourceView } from './preview-file'

afterEach(() => {
  releaseFindScope()
  cleanup()
})

const LINES = Array.from({ length: 3000 }, (_, i) => `plain line ${i + 1}`)
LINES[9] = 'const needle = 1'
LINES[2499] = 'const needle = 2'
const TEXT = LINES.join('\n')

function renderInScope(node: ReactNode) {
  const view = render(
    <I18nProvider configClient={null} initialLocale="en">
      <div data-find-scope="preview">{node}</div>
    </I18nProvider>
  )

  return view.container.querySelector<HTMLElement>('[data-find-scope="preview"]')!
}

function find(scope: HTMLElement, findNext: boolean) {
  let result = { activeOrdinal: 0, count: 0 }

  act(() => {
    result = performScopedFind(scope, 'const needle', { findNext, forward: true })
  })

  return result
}

function activeText(scope: HTMLElement) {
  return [...scope.querySelectorAll('mark[data-find-active]')].map(mark => mark.textContent).join('')
}

describe('find in a windowed file preview', () => {
  it('SourceView: counts and steps to a match far outside the mounted window', () => {
    const scope = renderInScope(<SourceView filePath="/tmp/big.txt" language="text" text={TEXT} />)

    // Windowed: line 2500 is not in the DOM at the top of the file.
    expect(scope.textContent).not.toContain('const needle = 2')

    expect(find(scope, false)).toEqual({ activeOrdinal: 1, count: 2 })
    expect(activeText(scope)).toBe('const needle')

    expect(find(scope, true)).toEqual({ activeOrdinal: 2, count: 2 })
    // The window moved to the match's row and it is the active highlight.
    expect(scope.textContent).toContain('const needle = 2')
    const active = scope.querySelector('mark[data-find-active]')!
    expect(active.closest('[data-find-row-start]')!.textContent).toContain('const needle = 2')
    expect(activeText(scope)).toBe('const needle')

    // Wraps back to the top match.
    expect(find(scope, true)).toEqual({ activeOrdinal: 1, count: 2 })
    expect(scope.textContent).toContain('const needle = 1')
  })

  it('SourceView: never matches the line-number gutter', () => {
    const scope = renderInScope(<SourceView filePath="/tmp/small.txt" language="text" text={'alpha\nbeta\ngamma'} />)

    let result = { activeOrdinal: 0, count: 0 }
    act(() => {
      result = performScopedFind(scope, '2', { findNext: false, forward: true })
    })

    expect(result.count).toBe(0)
    expect(scope.querySelector('mark')).toBeNull()
  })

  it('FileDiffPanel (full-file preview diff): reaches a match on a distant unchanged row', () => {
    const diff = ['--- a/big.txt', '+++ b/big.txt', '@@ -1,1 +1,1 @@', '-plain line 0', '+plain line 1'].join('\n')
    const scope = renderInScope(
      <FileDiffPanel className="h-full" diff={diff} fullText={TEXT} path="/tmp/big.txt" showLineNumbers />
    )

    expect(scope.textContent).not.toContain('const needle = 2')
    expect(find(scope, false).count).toBe(2)

    expect(find(scope, true)).toEqual({ activeOrdinal: 2, count: 2 })
    const row = scope.querySelector('mark[data-find-active]')!.closest('[data-find-row]')!
    expect(row.textContent).toBe('const needle = 2')
  })
})
