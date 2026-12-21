import { cleanup, render } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { MarkdownTextContent } from './markdown-text'

afterEach(cleanup)

// What the reader sees: the number each <li> displays, as the browser counts it
// (an explicit value wins; otherwise the list's start plus the item's index).
function shownNumbers(container: HTMLElement): number[] {
  const list = container.querySelector('ol')

  expect(list, 'an ordered list renders').not.toBeNull()
  const start = Number(list!.getAttribute('start') ?? 1)

  return [...list!.querySelectorAll(':scope > li')].map((li, i) => {
    const value = li.getAttribute('value')

    return value === null ? start + i : Number(value)
  })
}

describe('ordered lists show the numbers the model wrote', () => {
  it.each([
    ['picked items', '1. one\n3. three\n6. six', [1, 3, 6]],
    ['a countdown', '3. bronze\n2. silver\n1. gold', [3, 2, 1]],
    ['a sequential list', '1. a\n2. b\n3. c', [1, 2, 3]],
    ['a list starting later', '4. d\n5. e', [4, 5]],
    ['lazy numbering still counts up', '1. a\n1. b\n1. c', [1, 2, 3]]
  ])('%s', (_label, text, expected) => {
    const { container } = render(<MarkdownTextContent isRunning={false} text={`Steps:\n\n${text}\n`} />)

    expect(shownNumbers(container)).toEqual(expected)
  })
})
