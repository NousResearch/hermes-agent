import { cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  PREVIEW_SELECTION_AREA,
  type PreviewSelection,
  type PreviewSelectionContribution
} from '@/contrib/preview-selection'
import { registry } from '@/contrib/registry'

import { MarkdownPreview, PreviewSelectAllScroller } from './preview-file'
import { previewSelectionFromFilePreview } from './preview-selection'

// The observer coalesces a drag into one delivery per settled selection; the test
// has to cross that window explicitly.
const SETTLE_MS = 150

const SOURCE = ['# Title', '', 'first paragraph', '', 'second paragraph'].join('\n')

const disposers: Array<() => void> = []

function subscribe(id: string, onSelection: PreviewSelectionContribution['onSelection']) {
  disposers.push(
    registry.register({
      id,
      area: PREVIEW_SELECTION_AREA,
      data: { onSelection } satisfies PreviewSelectionContribution
    })
  )
}

function FilePreview({ filePath }: { filePath?: string }) {
  return (
    <PreviewSelectAllScroller className="preview" filePath={filePath}>
      <MarkdownPreview filePath={filePath} text={SOURCE} />
    </PreviewSelectAllScroller>
  )
}

function selectContents(node: Element) {
  const selection = window.getSelection()!
  const range = window.document.createRange()

  range.selectNodeContents(node)
  selection.removeAllRanges()
  selection.addRange(range)
}

// jsdom does not fire `selectionchange` when a range changes; a real browser does,
// so the test fires the event the observer listens to and then crosses the settle
// window — the same order a user's drag produces.
function settle() {
  window.document.dispatchEvent(new Event('selectionchange'))
  vi.advanceTimersByTime(SETTLE_MS)
}

beforeEach(() => {
  vi.useFakeTimers()
})

afterEach(() => {
  cleanup()
  disposers.splice(0).forEach(dispose => dispose())
  window.getSelection()?.removeAllRanges()
  vi.useRealTimers()
})

describe('preview.selection', () => {
  it('hands a subscribed plugin all four fields for a selection in a file preview', () => {
    const seen: PreviewSelection[] = []

    subscribe('listener', selection => seen.push(selection))
    render(<FilePreview filePath="docs/plan.md" />)

    selectContents(window.document.querySelector('[data-preview-file]')!.querySelector('p')!)
    settle()

    expect(seen).toHaveLength(1)
    expect(seen[0]).toEqual({
      excerpt: 'first paragraph',
      file: 'docs/plan.md',
      line_end: 3,
      line_start: 3
    })
  })

  it('reports the two lines a selection that crosses blocks came from', () => {
    const seen: PreviewSelection[] = []

    subscribe('listener', selection => seen.push(selection))
    render(<FilePreview filePath="docs/plan.md" />)

    const paragraphs = window.document.querySelectorAll('p')
    const selection = window.getSelection()!
    const range = window.document.createRange()

    range.setStart(paragraphs[0]!, 0)
    range.setEnd(paragraphs[1]!, paragraphs[1]!.childNodes.length)
    selection.removeAllRanges()
    selection.addRange(range)
    settle()

    expect(seen).toHaveLength(1)
    expect(seen[0]!.line_start).toBe(3)
    expect(seen[0]!.line_end).toBe(5)
    expect(seen[0]!.excerpt).toContain('first paragraph')
    expect(seen[0]!.excerpt).toContain('second paragraph')
  })

  it('says nothing for a selection in a body that is not showing a file', () => {
    const seen: PreviewSelection[] = []

    subscribe('listener', selection => seen.push(selection))
    render(<FilePreview />)

    selectContents(window.document.querySelector('p')!)
    settle()

    expect(seen).toHaveLength(0)
    expect(previewSelectionFromFilePreview()).toBeNull()
  })

  it('delivers one settled selection once, not every intermediate state of the drag', () => {
    const seen: PreviewSelection[] = []

    subscribe('listener', selection => seen.push(selection))
    render(<FilePreview filePath="docs/plan.md" />)

    const paragraph = window.document.querySelector('p')!

    selectContents(paragraph)
    window.document.dispatchEvent(new Event('selectionchange'))
    window.document.dispatchEvent(new Event('selectionchange'))
    settle()

    expect(seen).toHaveLength(1)
  })

  it('keeps a throwing handler from eating the selection for the others', () => {
    const seen: PreviewSelection[] = []

    subscribe('broken', () => {
      throw new Error('broken plugin')
    })
    subscribe('listener', selection => seen.push(selection))
    render(<FilePreview filePath="docs/plan.md" />)

    selectContents(window.document.querySelector('p')!)
    settle()

    expect(seen).toHaveLength(1)
  })

  it('reads the line a source-view row names', () => {
    const seen: PreviewSelection[] = []

    subscribe('listener', selection => seen.push(selection))
    render(
      <PreviewSelectAllScroller className="preview" filePath="src/app.ts">
        <div data-source-line="42">const answer = 42</div>
      </PreviewSelectAllScroller>
    )

    selectContents(window.document.querySelector('[data-source-line]')!)
    settle()

    expect(seen).toEqual([
      { excerpt: 'const answer = 42', file: 'src/app.ts', line_end: 42, line_start: 42 }
    ])
  })
})
