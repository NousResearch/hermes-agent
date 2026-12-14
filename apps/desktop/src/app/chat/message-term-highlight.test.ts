// @vitest-environment jsdom
import { afterEach, describe, expect, it } from 'vitest'

import { clearTermHighlights, findTermRanges, highlightTerms } from './message-term-highlight'

const mount = (html: string): HTMLElement => {
  const root = document.createElement('div')

  root.innerHTML = html
  document.body.appendChild(root)

  return root
}

afterEach(() => {
  clearTermHighlights()
  document.body.innerHTML = ''
})

describe('findTermRanges', () => {
  it('finds every case-insensitive occurrence of every term', () => {
    expect(findTermRanges('TCCS then tccs', ['tccs'])).toEqual([
      { end: 4, start: 0 },
      { end: 14, start: 10 }
    ])
  })

  it('merges a phrase with the shorter term nested inside it', () => {
    expect(findTermRanges('重启网关后重试', ['重启网关', '网关'])).toEqual([{ end: 4, start: 0 }])
  })

  it('ignores blank terms', () => {
    expect(findTermRanges('abc', ['  ', ''])).toEqual([])
  })
})

describe('highlightTerms', () => {
  it('wraps each match in a mark and keeps the text intact', () => {
    const root = mount('<p>之前<a href="#">命中消息</a>面板没有高亮</p>')

    expect(highlightTerms(root, ['命中消息'], 60_000)).toBe(1)

    const marks = [...root.querySelectorAll('mark.search-hit-term')]

    expect(marks.map(mark => mark.textContent)).toEqual(['命中消息'])
    expect(root.textContent).toBe('之前命中消息面板没有高亮')
  })

  it('marks occurrences inside links and code, but never nests marks', () => {
    const root = mount('<p>see <code>tccs</code> and <a href="#">TCCS</a></p>')

    highlightTerms(root, ['tccs'], 60_000)
    highlightTerms(root, ['tccs'], 60_000)

    expect(root.querySelectorAll('mark.search-hit-term')).toHaveLength(2)
    expect(root.querySelectorAll('mark.search-hit-term mark')).toHaveLength(0)
  })

  it('restores the original text when cleared', () => {
    const root = mount('<p>alpha 高亮 omega</p>')

    highlightTerms(root, ['高亮'], 60_000)
    clearTermHighlights()

    expect(root.querySelectorAll('mark').length).toBe(0)
    expect(root.innerHTML).toBe('<p>alpha 高亮 omega</p>')
  })

  it('returns zero for an empty term list or a detached root', () => {
    expect(highlightTerms(mount('<p>x</p>'), [], 60_000)).toBe(0)
    expect(highlightTerms(document.createElement('p'), ['x'], 60_000)).toBe(0)
  })
})
