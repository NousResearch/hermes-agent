// @vitest-environment jsdom
/**
 * What an open find bar does NOT redo: rescanning an unchanged file, re-wrapping rows whose marks
 * still stand, or inspecting changes elsewhere in the app. And what must still invalidate each.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { activeFindHitsWithin, findHitTextsWithin, findHitsWithin } from '@/test/jsdom'

import {
  captureFindScope,
  currentFindScope,
  performScopedFind,
  releaseFindScope,
  type ScopedFindResult
} from './find-in-page-scope'
import { findOccurrences, foldCase, highlightMatches } from './find-text-match'
import { registerFindVirtualSource } from './find-virtual-source'

const CHUNK = 5
const settle = () => new Promise(resolve => setTimeout(resolve, 0))
const NEXT = { findNext: true, forward: true }
const FIRST = { findNext: false, forward: true }

afterEach(() => {
  releaseFindScope()
  document.body.innerHTML = ''
})

/** Token-split chunk markup, as the source view's highlighter renders it. */
const chunkHtml = (lines: readonly string[]) =>
  `<pre><code class="block">${lines
    .map(
      line =>
        `<span class="line">${line
          .split(/( )/)
          .map(token => `<span>${token}</span>`)
          .join('')}</span>`
    )
    .join('\n')}</code></pre>`

/** A chunked windowed view that, like React, keeps the element of every chunk that stays mounted. */
function plantView(rows: string[], windowChunks = 3) {
  const zone = document.createElement('div')
  zone.setAttribute('data-tree-group', 'side')
  zone.innerHTML = '<div data-find-scope="preview" tabindex="-1"><div class="scroller"></div></div>'
  document.body.appendChild(zone)
  const scope = zone.querySelector<HTMLElement>('[data-find-scope]')!
  const scroller = scope.querySelector<HTMLElement>('.scroller')!
  const chunks = new Map<number, HTMLElement>()
  let first = 0

  const scrollTo = (chunk: number) => {
    first = Math.max(0, Math.min(chunk, Math.ceil(rows.length / CHUNK) - windowChunks))

    for (const [index, element] of chunks) {
      if (index < first || index >= first + windowChunks) {
        element.remove()
        chunks.delete(index)
      }
    }

    for (let index = first; index < first + windowChunks; index += 1) {
      const element = chunks.get(index) ?? document.createElement('div')

      if (!chunks.has(index)) {
        element.setAttribute('data-find-row-start', String(index * CHUNK))
        element.innerHTML = chunkHtml(rows.slice(index * CHUNK, (index + 1) * CHUNK))
        chunks.set(index, element)
      }

      scroller.appendChild(element)
    }
  }

  scrollTo(0)

  const revealRow = (row: number) => {
    const chunk = Math.floor(row / CHUNK)

    if (chunk < first || chunk >= first + windowChunks) {
      scrollTo(chunk - 1)
    }
  }

  let source = registerFindVirtualSource(scroller, { revealRow, rows })

  const replaceRows = (next: string[]) => {
    source()
    rows = next
    chunks.forEach(element => element.remove())
    chunks.clear()
    scrollTo(first)
    source = registerFindVirtualSource(scroller, { revealRow, rows })
  }

  return { chunks, replaceRows, scope, scroller, scrollTo, zone }
}

const marksIn = (root: Element) => findHitsWithin(root)
const activeRow = (root: Element) =>
  activeFindHitsWithin(root)[0]?.startContainer.parentElement?.closest('.line')?.textContent

function open(scope: HTMLElement) {
  scope.focus()
  const onResult = vi.fn<(result: ScopedFindResult) => void>()
  const onRetarget = vi.fn()
  captureFindScope({}, { onResult, onRetarget })

  return { onResult, onRetarget }
}

describe('rows that are already highlighted', () => {
  const rows = Array.from({ length: 60 }, (_, i) => `const needle ${i}`)

  it('stepping inside the window moves the active range without changing DOM text nodes', () => {
    const { scope } = plantView([...rows])
    performScopedFind(scope, 'const needle', FIRST)
    const before = [...scope.querySelectorAll('span')]

    expect(performScopedFind(scope, 'CONST needle', NEXT)).toEqual({ activeOrdinal: 2, count: 60 })
    expect([...scope.querySelectorAll('span')]).toEqual(before)
    expect(activeRow(scope)).toBe('const needle 1')
    expect(activeRow(scope)).toBe('const needle 1')
    const active = activeFindHitsWithin(scope)
    expect(active.map(range => range.toString())).toEqual(['const', ' ', 'needle'])
    // Three Range pieces paint one logical cross-token hit; one starts on the active line.
    expect(
      active.filter(
        range =>
          range.startContainer.parentElement?.closest('.line') ===
          active[0]!.startContainer.parentElement?.closest('.line')
      )
    ).toHaveLength(3)
  })

  it('a window scroll highlights the chunk that came in; unchanged chunk text stays intact', async () => {
    const { chunks, scope, scrollTo } = plantView([...rows])
    const { onResult } = open(scope)
    performScopedFind(scope, 'needle', FIRST)
    const stayed = marksIn(chunks.get(2)!)

    scrollTo(1)
    await settle()

    expect(marksIn(chunks.get(2)!).length).toBe(stayed.length)
    expect(marksIn(chunks.get(3)!)).toHaveLength(CHUNK)
    // Row 0 is off window now: no active mark, but the position is kept.
    expect(activeRow(scope)).toBeUndefined()
    expect(onResult).toHaveBeenLastCalledWith({ activeOrdinal: 1, count: 60 })
    expect(performScopedFind(scope, 'needle', NEXT).activeOrdinal).toBe(2)
    expect(activeRow(scope)).toBe('const needle 1')
  })

  it.each([
    ['its DOM was rebuilt', (el: HTMLElement) => (el.innerHTML = chunkHtml(rows.slice(0, CHUNK)))],
    [
      'a text node changed in place',
      (el: HTMLElement) => (el.querySelector('.line')!.lastChild!.textContent = 'needle')
    ],
    [
      'a foreign mark appeared',
      (el: HTMLElement) => el.insertAdjacentHTML('beforeend', '<mark class="find-hit">x</mark>')
    ]
  ])('re-highlights a chunk when %s', (_name, touch) => {
    const { chunks, scope } = plantView([...rows])
    performScopedFind(scope, 'needle', FIRST)
    touch(chunks.get(0)!)
    performScopedFind(scope, 'needle', NEXT)

    const expected = chunks.get(0)!.textContent.split('needle').length - 1
    expect(marksIn(chunks.get(0)!).map(range => range.toString())).toEqual(Array(expected).fill('needle'))
  })

  it('reads the row from the container each time, so a recycled container maps to its new rows', () => {
    const same = Array.from({ length: 30 }, () => 'needle')
    const { chunks, scope, scroller } = plantView(same)
    performScopedFind(scope, 'needle', FIRST)
    // The same three elements now stand for rows 15-29.
    ;[...chunks.values()].forEach((element, i) => element.setAttribute('data-find-row-start', String(15 + i * CHUNK)))
    performScopedFind(scope, 'needle', { findNext: false, forward: false })

    expect(activeFindHitsWithin(scroller).at(-1)!.startContainer.parentElement?.closest('.line')?.textContent).toBe(
      'needle'
    )
  })
})

describe('the whole-file match list', () => {
  it('is scanned once per file and query, and again when either changes', () => {
    const rows = Array.from({ length: 40 }, (_, i) => `needle ${i}`)
    const { replaceRows, scope } = plantView(rows)
    const scan = vi.spyOn(rows, 'forEach')

    performScopedFind(scope, 'needle', FIRST)
    performScopedFind(scope, 'needle', NEXT)
    performScopedFind(scope, 'Needle', NEXT)
    expect(scan).toHaveBeenCalledTimes(1)

    expect(performScopedFind(scope, 'needle 1', FIRST).count).toBe(11)
    expect(scan).toHaveBeenCalledTimes(2)

    replaceRows([...rows, 'needle 1 more'])
    expect(performScopedFind(scope, 'needle 1', NEXT)).toEqual({ activeOrdinal: 1, count: 12 })

    releaseFindScope()
    replaceRows(rows)
    performScopedFind(scope, 'needle 1', FIRST)
    expect(scan).toHaveBeenCalledTimes(3)
  })
})

describe('changes outside the view', () => {
  it('ignores a chat streaming beside the preview and unrelated panes hiding', async () => {
    const { scope } = plantView(Array.from({ length: 30 }, () => 'needle'))
    const chat = document.createElement('div')
    chat.innerHTML = '<div class="pane"><p>needle</p></div>'
    document.body.appendChild(chat)
    const { onResult } = open(scope)
    performScopedFind(scope, 'needle', FIRST)
    const beforeHtml = scope.innerHTML

    const streamed = document.createElement('div')
    const inspected = vi.spyOn(streamed, 'querySelector')
    chat.querySelector('.pane')!.append(streamed)
    chat.querySelector('.pane')!.setAttribute('data-pane-hidden', '')
    document.body.append(document.createElement('div'))
    await settle()

    expect(inspected).not.toHaveBeenCalled()
    expect(onResult).not.toHaveBeenCalled()
    expect(scope.innerHTML).toBe(beforeHtml)
  })

  it('still follows the view after its pane moves under other ancestors', async () => {
    const { scope, zone } = plantView(['needle', 'x', 'x', 'x', 'x'], 1)
    const { onResult, onRetarget } = open(scope)
    performScopedFind(scope, 'needle', FIRST)

    const layer = document.createElement('div')
    document.body.appendChild(layer)
    layer.appendChild(zone)
    await settle()

    // The new ancestor hides it, and another preview shows in the same zone.
    const other = document.createElement('div')
    other.setAttribute('data-tree-group', 'side')
    other.innerHTML = '<div data-find-scope="preview"><p>needle</p><p>needle</p></div>'
    document.body.appendChild(other)
    layer.setAttribute('data-pane-hidden', '')
    await settle()

    expect(onRetarget).toHaveBeenLastCalledWith(other.firstElementChild)
    expect(onResult).toHaveBeenLastCalledWith({ activeOrdinal: 1, count: 2 })
  })

  it('goes to 0/0 while hidden and comes back when the same pane is shown again', async () => {
    const { scope, zone } = plantView(['needle', 'needle', 'x', 'x', 'x'], 1)
    const { onResult } = open(scope)
    performScopedFind(scope, 'needle', FIRST)

    zone.setAttribute('data-pane-hidden', '')
    await settle()
    expect(onResult).toHaveBeenLastCalledWith({ activeOrdinal: 0, count: 0 })
    expect(currentFindScope()).toBeNull()

    zone.removeAttribute('data-pane-hidden')
    await settle()
    expect(onResult).toHaveBeenLastCalledWith({ activeOrdinal: 1, count: 2 })

    // Watching its ancestors again: a second hide is noticed too.
    zone.setAttribute('data-pane-hidden', '')
    await settle()
    expect(onResult).toHaveBeenLastCalledWith({ activeOrdinal: 0, count: 0 })
  })
})

it('reused paint equals a from-scratch paint through random scrolls, renders, edits and steps', async () => {
  let state = 11
  const random = (n: number) => (state = (state * 1103515245 + 12345) & 0x7fffffff) % n
  const words = ['const', 'needle', 'need', 'le', 'a needle', 'NEEDLE', 'x']
  const line = () => Array.from({ length: 1 + random(4) }, () => words[random(words.length)]).join(' ')
  const rows = Array.from({ length: 80 }, line)
  const view = plantView(rows)
  open(view.scope)
  let live = [...rows]
  let query = 'needle'
  let ordinal = performScopedFind(view.scope, query, FIRST).activeOrdinal

  for (let round = 0; round < 250; round += 1) {
    const action = random(6)
    const chunk = [...view.chunks.keys()][random(3)]!

    if (action === 0) {
      view.scrollTo(random(14))
    } else if (action === 1) {
      view.chunks.get(chunk)!.innerHTML = chunkHtml(live.slice(chunk * CHUNK, (chunk + 1) * CHUNK))
    } else if (action === 2) {
      live = live.map((text, row) => (row === chunk * CHUNK ? line() : text))
      view.replaceRows(live)
      ordinal = 0
    } else if (action === 3) {
      query = ['needle', 'const', 'needle const', 'zzz'][random(4)]!
      ordinal = performScopedFind(view.scope, query, FIRST).activeOrdinal
    } else {
      const total = live.reduce((sum, text) => sum + findOccurrences(text, foldCase(query)).length, 0)
      const result = performScopedFind(view.scope, query, NEXT)
      expect(result).toEqual({ activeOrdinal: total ? (ordinal % total) + 1 : 0, count: total })
      ordinal = result.activeOrdinal
    }

    await settle()

    for (const [index, element] of view.chunks) {
      const fresh = document.createElement('div')
      fresh.innerHTML = chunkHtml(live.slice(index * CHUNK, (index + 1) * CHUNK))
      expect(element.innerHTML).toBe(fresh.innerHTML)
      expect(element.textContent).toBe(fresh.textContent)
    }
  }
})
