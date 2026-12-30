import { cleanup, render } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { FileDiffPanel } from './diff-lines'

afterEach(cleanup)

// jsdom has no layout, so compare what shifts a column: the vertical spacing between the shared grid
// and its first row.
const VERTICAL_SPACING = /^-?(?:p|py|pt|m|my|mt|top|translate-y)-/

function spacingAbove(row: Element, grid: Element): string[] {
  const found: string[] = []

  for (let node: Element | null = row; node && node !== grid; node = node.parentElement) {
    found.push(...[...node.classList].filter(name => VERTICAL_SPACING.test(name)))
  }

  return found
}

it('starts the line numbers level with the code they number', () => {
  const { container } = render(
    <FileDiffPanel
      diff={'@@ -1,2 +1,2 @@\n one\n-two\n+TWO\n'}
      fullText={'one\nTWO\n'}
      path="a.unknown"
      showLineNumbers
    />
  )

  const code = container.querySelector('[data-find-row="0"]')!
  const grid = code.closest('.grid')!
  const number = [...grid.querySelectorAll('div')].find(cell => cell.textContent === '1')!

  expect(code.textContent).toBe('one')
  expect(spacingAbove(number, grid)).toEqual(spacingAbove(code, grid))
})
