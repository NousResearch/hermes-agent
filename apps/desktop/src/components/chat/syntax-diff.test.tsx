import { cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { type DiffLine, FileDiffPanel } from './diff-lines'
import SyntaxDiff from './syntax-diff'

afterEach(() => {
  cleanup()
})

const LINES: DiffLine[] = [
  { kind: 'remove', text: 'const a = 1' },
  { kind: 'add', text: 'const a = 2' },
  { kind: 'context', text: '' }
]

describe('SyntaxDiff', () => {
  it('renders one tinted, highlighted .line per diff row', () => {
    const { container } = render(<SyntaxDiff language="typescript" lines={LINES} />)
    const rows = container.querySelectorAll('pre.shiki > code > span.line')

    expect(rows).toHaveLength(3)
    expect(rows[0].className).toContain('bg-(--ui-diff-remove-background)')
    expect(rows[1].className).toContain('bg-(--ui-diff-add-background)')
    expect(rows[2].childNodes).toHaveLength(0)
    expect(rows[1].textContent).toBe('const a = 2')
    expect((rows[1].firstElementChild as HTMLElement).style.color).toContain('light-dark(')
  })
})

describe('FileDiffPanel windowed rows', () => {
  it('colors tokens in the file language once the highlighter loads', async () => {
    const diff = '@@ -1,1 +1,1 @@\n-const a = 1\n+const a = 2\n'
    const { container } = render(<FileDiffPanel diff={diff} path="file.ts" showLineNumbers />)

    await waitFor(() => expect(container.querySelector('span[style*="color"]')).not.toBeNull())
    expect(container.textContent).toContain('const a = 2')
  })
})
