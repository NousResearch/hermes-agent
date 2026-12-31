// @vitest-environment jsdom
/**
 * Unit tests for the renderer-side find walker.
 *
 * These tests plant DOM by hand and drive the walker directly so the
 * behavior is auditable without spinning up the React store. The end-to-
 * end behavior (open / setFindQuery / step) is covered by find-bar.test.tsx.
 */

import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  activeFindHitTexts,
  activeFindHitsWithin,
  activeFindRange,
  findHitTextsWithin,
  findHitsWithin
} from '@/test/jsdom'

import {
  captureFindScope,
  currentFindScope,
  performScopedFind,
  recaptureFindScope,
  releaseFindScope,
  resolveCurrentFindScope
} from './find-in-page-scope'
import { registerFindVirtualSource } from './find-virtual-source'

function plantSurface(id: string, html: string, hidden = false): HTMLElement {
  const root = document.createElement('div')

  root.id = id
  root.setAttribute('data-chat-surface', '')

  if (hidden) {
    root.setAttribute('data-pane-hidden', '')
  }

  root.innerHTML = html
  document.body.appendChild(root)

  return root
}

afterEach(() => {
  // Detach every watcher a case left open so it cannot repaint the next one.
  releaseFindScope()
  document.body.innerHTML = ''
})

describe('resolveCurrentFindScope', () => {
  it('returns the foreground chat surface and skips hidden ones', () => {
    plantSurface('background', 'hidden chat', true)
    const foreground = plantSurface('foreground', 'visible chat')

    expect(resolveCurrentFindScope()?.id).toBe('foreground')
    // Marking it lets currentFindScope find it without re-resolving.
    captureFindScope()
    expect(currentFindScope()?.id).toBe('foreground')
  })

  it('returns null when no chat surface is mounted', () => {
    expect(resolveCurrentFindScope()).toBeNull()
  })

  it('returns the FIRST visible chat surface in document order', () => {
    // queryVisible follows document order — the first matching surface
    // wins. Visibility (hidden panes are skipped) is the only filter.
    plantSurface('first', 'one')
    plantSurface('second', 'two')

    expect(resolveCurrentFindScope()?.id).toBe('first')
  })
})

describe('resolveCurrentFindScope — focused file preview (#174650)', () => {
  function plantPreview(groupId: string, html: string, hidden = false): HTMLElement {
    const zone = document.createElement('div')
    zone.setAttribute('data-tree-group', groupId)

    const root = document.createElement('div')
    root.setAttribute('data-find-scope', 'preview')
    root.tabIndex = -1
    root.innerHTML = html

    if (hidden) {
      root.setAttribute('data-pane-hidden', '')
    }

    zone.appendChild(root)
    document.body.appendChild(zone)

    return root
  }

  it('picks the preview when DOM focus is inside it', () => {
    plantSurface('chat', 'needle')
    const preview = plantPreview('side', '<p>needle</p>')

    preview.focus()

    expect(resolveCurrentFindScope()).toBe(preview)
  })

  it('picks the preview in the active zone when nothing holds DOM focus', () => {
    plantSurface('chat', 'needle')
    const preview = plantPreview('side', '<p>needle</p>')

    expect(resolveCurrentFindScope({ activeGroupId: 'side' })).toBe(preview)
    expect(resolveCurrentFindScope({ activeGroupId: 'other' })?.id).toBe('chat')
    expect(resolveCurrentFindScope()?.id).toBe('chat')
  })

  it('lets DOM focus in the chat beat a stale active preview zone', () => {
    const chat = plantSurface('chat', '<textarea></textarea>')
    plantPreview('side', '<p>needle</p>')

    chat.querySelector('textarea')!.focus()

    expect(resolveCurrentFindScope({ activeGroupId: 'side' })).toBe(chat)
  })

  it('skips a preview kept alive behind another tab', () => {
    plantSurface('chat', 'needle')
    plantPreview('side', '<p>needle</p>', true)

    expect(resolveCurrentFindScope({ activeGroupId: 'side' })?.id).toBe('chat')
  })

  it('re-resolves when the captured preview root is remounted', () => {
    const first = plantPreview('side', '<p>needle</p>')

    expect(captureFindScope({ activeGroupId: 'side' })).toBe(first)

    // Switching preview tabs replaces the content root wholesale.
    const zone = first.parentElement!
    first.remove()
    const second = document.createElement('div')
    second.setAttribute('data-find-scope', 'preview')
    second.textContent = 'needle'
    zone.appendChild(second)

    expect(currentFindScope()).toBe(second)
    expect(second.hasAttribute('data-find-root')).toBe(true)
  })

  it('stays on the preview while it reloads instead of jumping to the chat', () => {
    const chat = plantSurface('chat', '<p>needle in chat</p>')
    const first = plantPreview('side', '<p>needle</p>')

    expect(captureFindScope({ activeGroupId: 'side' })).toBe(first)

    // A file re-read swaps the content root for the loader.
    const zone = first.parentElement!
    first.remove()

    expect(currentFindScope()).toBeNull()
    expect(chat.hasAttribute('data-find-root')).toBe(false)

    // The re-read lands: the scope follows the preview in the same zone.
    const reloaded = document.createElement('div')
    reloaded.setAttribute('data-find-scope', 'preview')
    reloaded.innerHTML = '<p>needle</p>'
    zone.appendChild(reloaded)

    expect(currentFindScope()).toBe(reloaded)
    expect(performScopedFind(reloaded, 'needle', { forward: true, findNext: false }).count).toBe(1)
    expect(chat.querySelector('mark')).toBeNull()
  })

  it('does not adopt a preview from another zone after the captured one unmounts', () => {
    plantSurface('chat', 'needle')
    const first = plantPreview('side', '<p>needle</p>')
    const other = plantPreview('elsewhere', '<p>needle</p>')

    captureFindScope({ activeGroupId: 'side' })
    first.remove()

    expect(currentFindScope()).toBeNull()
    expect(other.hasAttribute('data-find-root')).toBe(false)
  })

  it('finds a kept-alive preview body hosted outside its zone element', () => {
    plantSurface('chat', 'needle')
    // The zone element only holds the slot + the mode switcher; the kept body
    // renders in a [data-pane-host] that repeats the zone's group id.
    const zone = document.createElement('div')
    zone.setAttribute('data-tree-group', 'side')
    zone.innerHTML = '<div role="tablist"><button>Source</button></div><div data-pane-slot=""></div>'
    const host = document.createElement('div')
    host.setAttribute('data-pane-host', 'preview-pane')
    host.setAttribute('data-tree-group', 'side')
    host.innerHTML = '<div data-find-scope="preview" tabindex="-1"><p>needle</p></div>'
    document.body.append(zone, host)

    // Focus on the Source button sits outside the marked content.
    zone.querySelector('button')!.focus()

    expect(resolveCurrentFindScope({ activeGroupId: 'side' })).toBe(host.querySelector('[data-find-scope]'))
  })
})

describe('performScopedFind', () => {
  it('wraps every (case-insensitive) match in a <mark> and counts them', () => {
    const surface = plantSurface('surface', '<p>NEEDLE needle Needle</p>')

    const result = performScopedFind(surface, 'needle', { forward: true, findNext: false })

    expect(result.count).toBe(3)
    expect(result.activeOrdinal).toBe(1)
    expect(findHitsWithin(surface).length).toBe(3)
    // The first <mark> carries the active marker.
    expect(activeFindHitsWithin(surface).length).toBe(1)
  })

  it('returns zero counts when the query has no matches and leaves the DOM untouched', () => {
    const surface = plantSurface('surface', '<p>hello world</p>')

    const result = performScopedFind(surface, 'nothing', { forward: true, findNext: false })

    expect(result).toEqual({ count: 0, activeOrdinal: 0 })
    expect(findHitsWithin(surface).length).toBe(0)
    expect(surface.querySelector('p')?.textContent).toBe('hello world')
  })

  it('clears highlights and zeroes the counter when the query is empty', () => {
    const surface = plantSurface('surface', '<p>needle in a haystack</p>')
    performScopedFind(surface, 'needle', { forward: true, findNext: false })
    expect(findHitsWithin(surface).length).toBe(1)

    const result = performScopedFind(surface, '', { forward: true, findNext: false })

    expect(result).toEqual({ count: 0, activeOrdinal: 0 })
    expect(findHitsWithin(surface).length).toBe(0)
    // Original text restored.
    expect(surface.querySelector('p')?.textContent).toBe('needle in a haystack')
  })

  it('advances the active mark on findNext and walks back on findPrevious', () => {
    const surface = plantSurface('surface', '<p>a a a a</p>')
    performScopedFind(surface, 'a', { forward: true, findNext: false })

    const first = findHitsWithin(surface)
    expect(first.length).toBe(4)
    expect(activeFindHitsWithin(surface).map(range => range.toString())).toEqual(['a'])

    // Step forward twice; the active ordinal cycles 1 → 2 → 3.
    let result = performScopedFind(surface, 'a', { forward: true, findNext: true })
    expect(result.activeOrdinal).toBe(2)
    result = performScopedFind(surface, 'a', { forward: true, findNext: true })
    expect(result.activeOrdinal).toBe(3)

    // Step backward once → 2.
    result = performScopedFind(surface, 'a', { forward: false, findNext: true })
    expect(result.activeOrdinal).toBe(2)

    // Wrap: from the last match forward wraps to 1.
    performScopedFind(surface, 'a', { forward: true, findNext: true })
    performScopedFind(surface, 'a', { forward: true, findNext: true }) // → 4
    result = performScopedFind(surface, 'a', { forward: true, findNext: true }) // → wraps to 1
    expect(result.activeOrdinal).toBe(1)

    // Backward wrap: from 1 → 4.
    result = performScopedFind(surface, 'a', { forward: false, findNext: true })
    expect(result.activeOrdinal).toBe(4)
  })

  it('lands on the LAST match when entering find mode backwards', () => {
    const surface = plantSurface('surface', '<p>a a a</p>')
    const result = performScopedFind(surface, 'a', { forward: false, findNext: false })

    expect(result.activeOrdinal).toBe(3)
  })

  it('does not re-wrap when the query differs only in case (fast path, triage #81778)', () => {
    // The marks store the ORIGINAL-CASE source slice, so a byte-equality
    // fast-path check fails on the first differently-cased match and every
    // Enter re-wraps, losing `data-find-active` and pinning the ordinal to
    // 1 forever. Case-insensitive comparison keeps stepping.
    const surface = plantSurface('surface', '<p>Hermes Hermes</p>')
    performScopedFind(surface, 'hermes', { forward: true, findNext: false })

    const before = [...findHitsWithin(surface)]
    const result = performScopedFind(surface, 'hermes', { forward: true, findNext: true })

    const after = [...findHitsWithin(surface)]
    expect(after.length).toBe(before.length)
    expect(after.map(range => range.toString())).toEqual(before.map(range => range.toString()))
    expect(result.count).toBe(2)
    expect(result.activeOrdinal).toBe(2)
  })

  it('re-wraps when a stale mark from an earlier query survives (fast path, #81778 review)', () => {
    // Regression: a mark left over from an earlier query can match the
    // current query case-insensitively even though the mark set no longer
    // covers every occurrence — the genuine mark was destroyed by a
    // re-render, the stale one survived, and the current query's live
    // matches arrived unwrapped. The fast path must not step on the stale
    // set — it must drop it and re-wrap, or the live match stays dark.
    const surface = plantSurface('surface', '<p>hermes</p>')
    performScopedFind(surface, 'hermes', { forward: true, findNext: false })
    // Re-render replaces the paragraph (destroying the genuine mark)…
    surface.querySelector('p')!.innerHTML = 'beta'
    // …but a stale mark survives the edit (external write / raced cleanup),
    // and the live content that matches the current query arrives unwrapped.
    surface.insertAdjacentHTML('beforeend', '<mark class="find-hit">Hermes</mark>')
    surface.insertAdjacentHTML('beforeend', '<p>hermes</p>')

    const result = performScopedFind(surface, 'hermes', { forward: true, findNext: true })

    // Re-wrapped: the stale mark's text is re-wrapped as a live occurrence
    // and the previously unwrapped match is wrapped too.
    expect(result.count).toBe(2)
    const marks = [...findHitsWithin(surface)]
    expect(marks.length).toBe(2)
    expect(marks.every(mark => mark.toString().toLowerCase() === 'hermes')).toBe(true)
  })

  it('re-wraps when new unmarked content contains the query (fast path, #81778 review)', () => {
    // Regression: content appended after the last wrap (streamed tokens,
    // external writes) carries no mark, so the existing marks no longer
    // cover every occurrence. Stepping must re-wrap instead of walking the
    // stale set, or the new match would never be highlighted.
    const surface = plantSurface('surface', '<p>needle</p>')
    performScopedFind(surface, 'needle', { forward: true, findNext: false })

    surface.insertAdjacentHTML('beforeend', '<p>needle</p>')

    const result = performScopedFind(surface, 'needle', { forward: true, findNext: true })

    expect(result.count).toBe(2)
    expect(findHitsWithin(surface).length).toBe(2)
  })

  it('re-wraps when the query changes (marks are not reused across queries)', () => {
    const surface = plantSurface('surface', '<p>alpha beta alpha</p>')
    performScopedFind(surface, 'alpha', { forward: true, findNext: false })
    expect(findHitsWithin(surface).length).toBe(2)

    performScopedFind(surface, 'beta', { forward: true, findNext: false })

    // The alpha marks are gone; the beta mark is wrapped.
    expect(findHitsWithin(surface).length).toBe(1)
    expect(findHitTextsWithin(surface)).toEqual(['beta'])
    expect(surface.querySelector('p')?.textContent).toBe('alpha beta alpha')
  })

  it('ignores text inside the FindBar search input itself (no self-match)', () => {
    // The walker skips any subtree that carries role="search" so a user
    // typing "needle" never matches the placeholder text in the input.
    const surface = plantSurface('surface', '')
    surface.innerHTML = `
      <div role="search"><input placeholder="needle placeholder" /></div>
      <p>needle haystack</p>
    `

    const result = performScopedFind(surface, 'needle', { forward: true, findNext: false })

    expect(result.count).toBe(1)
    expect(findHitsWithin(surface).length).toBe(1)
    // The mark lives inside the <p>, not inside the search overlay.
    expect(activeFindRange(surface)?.startContainer.parentElement?.closest('p')).toBeTruthy()
  })

  it('does not match inside <script> / <style> nodes', () => {
    const surface = plantSurface('surface', '')
    surface.innerHTML = `
      <script>const needle = 'literal'</script>
      <style>.needle { color: red }</style>
      <p>needle visible</p>
    `

    const result = performScopedFind(surface, 'needle', { forward: true, findNext: false })

    expect(result.count).toBe(1)
    expect(findHitTextsWithin(surface)).toEqual(['needle'])
  })

  it('keeps searching sibling subtrees after a fully-consumed text node', () => {
    // Regression (#81778 review): a text node that was entirely consumed by
    // a match used to null the walker's `current`, terminating the sibling
    // traversal — `<div>needle<span>needle</span></div>` only matched the
    // first occurrence. The sibling subtree must still be searched.
    const surface = plantSurface('surface', '<div>needle<span>needle</span></div><p>needle</p>')

    const result = performScopedFind(surface, 'needle', { forward: true, findNext: false })

    expect(result.count).toBe(3)
    expect(findHitsWithin(surface).length).toBe(3)
  })
})

describe('performScopedFind — matches across highlighted tokens', () => {
  it('matches a phrase split across syntax-token spans and activates every piece', () => {
    const surface = plantSurface(
      'surface',
      '<pre><code><span class="line"><span style="color:red">const</span><span> </span><span style="color:blue">value</span> = 1</span>\n' +
        '<span class="line"><span>const</span> other</span></code></pre>'
    )

    const result = performScopedFind(surface, 'const value', { forward: true, findNext: false })

    expect(result).toEqual({ count: 1, activeOrdinal: 1 })
    const marks = [...findHitsWithin(surface)]
    expect(marks.map(mark => mark.toString())).toEqual(['const', ' ', 'value'])
    expect(activeFindHitsWithin(surface)).toHaveLength(3)

    releaseFindScope()
    surface.setAttribute('data-find-root', '')
    releaseFindScope()
    expect(findHitsWithin(surface)).toHaveLength(0)
    expect(surface.textContent).toContain('const value = 1')
  })

  it('steps between cross-token hits as single matches', () => {
    const surface = plantSurface('surface', '<p><b>ne</b>edle</p><p>nee<i>dle</i></p><p>needle</p>')

    expect(performScopedFind(surface, 'needle', { forward: true, findNext: false })).toEqual({
      count: 3,
      activeOrdinal: 1
    })
    expect(performScopedFind(surface, 'needle', { forward: true, findNext: true })).toEqual({
      count: 3,
      activeOrdinal: 2
    })
    const active = activeFindHitTexts(surface)
    expect(active).toEqual(['nee', 'dle'])
    expect(performScopedFind(surface, 'needle', { forward: false, findNext: true })).toEqual({
      count: 3,
      activeOrdinal: 1
    })
  })

  it('ends a text block at block / flex / grid utility elements (code chunks), not at inline tokens', () => {
    // PlainCode renders 200-line chunks as adjacent <code class="block"> with no
    // newline between them: line 200 "…foo" + line 201 "bar…" is not "foobar".
    const surface = plantSurface(
      'surface',
      '<pre><code class="block whitespace-pre">a foo</code><code class="block whitespace-pre">bar b</code></pre>' +
        '<span class="block">foo</span><span class="block">bar</span>' +
        '<span class="flex">foo</span><span class="flex">bar</span>' +
        '<span class="grid">foo</span><span class="grid">bar</span>'
    )

    expect(performScopedFind(surface, 'foobar', { forward: true, findNext: false }).count).toBe(0)

    // Ordinary inline syntax tokens still join into one hit.
    const tokens = plantSurface('tokens', '<code><span class="text-a">foo</span><span class="text-b">bar</span></code>')

    expect(performScopedFind(tokens, 'foobar', { forward: true, findNext: false }).count).toBe(1)
  })

  it('never joins text across blocks or diff rows', () => {
    const surface = plantSurface(
      'surface',
      '<p>foo</p><p>bar</p><span data-find-row="0">foo</span><span data-find-row="1">bar</span>foo<br>bar'
    )

    expect(performScopedFind(surface, 'foobar', { forward: true, findNext: false }).count).toBe(0)
  })
})

describe('performScopedFind — windowed views', () => {
  /** A minimal windowed view: backing rows, only `[start, start+size)` mounted
   *  as token-split diff rows, and a revealRow that moves the window. */
  function plantWindowedView(rows: string[], size = 10) {
    const scope = document.createElement('div')
    scope.setAttribute('data-find-scope', 'preview')
    const scroller = document.createElement('div')
    const gutter = document.createElement('div')
    const body = document.createElement('div')
    scroller.append(gutter, body)
    scope.appendChild(scroller)
    document.body.appendChild(scope)

    const mount = (start: number) => {
      gutter.innerHTML = ''
      body.innerHTML = ''

      for (let row = start; row < Math.min(rows.length, start + size); row++) {
        const number = document.createElement('div')
        number.textContent = String(row + 1)
        gutter.appendChild(number)

        const line = document.createElement('span')
        line.setAttribute('data-find-row', String(row))
        // Split every word into its own token span, like a highlighter.
        for (const token of rows[row]!.split(/(\s+)/)) {
          const span = document.createElement('span')
          span.textContent = token
          line.appendChild(span)
        }
        body.appendChild(line)
      }
    }

    mount(0)
    const reveal = vi.fn((row: number) => mount(Math.max(0, row - 2)))
    registerFindVirtualSource(scroller, { revealRow: reveal, rows })

    return { body, gutter, reveal, scope }
  }

  it('counts and reaches matches on rows that are not mounted', () => {
    const rows = Array.from({ length: 2000 }, (_, i) => `line ${i}`)
    rows[3] = 'const value here'
    rows[1800] = 'const value there and const value again'
    const { body, reveal, scope } = plantWindowedView(rows)

    expect(performScopedFind(scope, 'const value', { forward: true, findNext: false })).toEqual({
      count: 3,
      activeOrdinal: 1
    })
    expect(reveal).toHaveBeenLastCalledWith(3)

    expect(performScopedFind(scope, 'const value', { forward: true, findNext: true })).toEqual({
      count: 3,
      activeOrdinal: 2
    })
    expect(reveal).toHaveBeenLastCalledWith(1800)
    const active = activeFindHitsWithin(body)
    expect(active.map(mark => mark.toString()).join('')).toBe('const value')
    expect(active[0]!.startContainer.parentElement?.closest('[data-find-row]')!.getAttribute('data-find-row')).toBe(
      '1800'
    )
    // The FIRST occurrence on that row is the active one.
    expect(findHitTextsWithin(body.querySelector('[data-find-row="1800"]')!)).toEqual([
      'const',
      ' ',
      'value',
      'const',
      ' ',
      'value'
    ])

    expect(performScopedFind(scope, 'const value', { forward: true, findNext: true }).activeOrdinal).toBe(3)
    // The SECOND occurrence on row 1800 is now the active one.
    const row1800 = activeFindHitsWithin(body.querySelector('[data-find-row="1800"]')!)
    expect(row1800.map(mark => mark.startOffset)).toHaveLength(3)
    expect(row1800.map(mark => mark.toString()).join('')).toBe('const value')

    // Wraps to the first match, back near the top.
    expect(performScopedFind(scope, 'const value', { forward: true, findNext: true }).activeOrdinal).toBe(1)
    expect(reveal).toHaveBeenLastCalledWith(3)

    // Backwards from the first wraps to the last.
    expect(performScopedFind(scope, 'const value', { forward: false, findNext: true }).activeOrdinal).toBe(3)
  })

  it('never highlights the line-number gutter', () => {
    const rows = Array.from({ length: 30 }, (_, i) => `row ${i}`)
    const { gutter, scope } = plantWindowedView(rows)

    expect(performScopedFind(scope, '1', { forward: true, findNext: false }).count).toBe(
      rows.join('').split('1').length - 1
    )
    expect(findHitsWithin(gutter)).toHaveLength(0)
  })

  it('maps a chunk of newline-separated rows back to the right row', () => {
    const rows = ['alpha', 'beta needle', 'gamma', 'needle delta']
    const scope = document.createElement('div')
    scope.setAttribute('data-find-scope', 'preview')
    const scroller = document.createElement('div')
    scroller.innerHTML =
      '<div data-find-row-start="0"><pre><code>' +
      rows
        .map(row => `<span class="line"><span>${row.replace(' ', '</span><span> </span><span>')}</span></span>`)
        .join('\n') +
      '</code></pre></div>'
    scope.appendChild(scroller)
    document.body.appendChild(scope)
    registerFindVirtualSource(scroller, { revealRow: () => {}, rows })

    performScopedFind(scope, 'needle', { forward: true, findNext: false })
    expect(performScopedFind(scope, 'needle', { forward: true, findNext: true })).toEqual({
      count: 2,
      activeOrdinal: 2
    })
    expect(activeFindRange(scroller)!.startContainer.parentElement?.closest('.line')!.textContent).toBe('needle delta')
  })

  it('starts at the first (or last) match after the backing rows change, keeping position on the same rows', async () => {
    const scope = document.createElement('div')
    scope.setAttribute('data-find-scope', 'preview')
    const scroller = document.createElement('div')
    scope.appendChild(scroller)
    document.body.appendChild(scope)

    const mount = (rows: readonly string[]) => {
      scroller.innerHTML = rows.map((row, index) => `<span data-find-row="${index}">${row}</span>`).join('')
    }

    const fileA = ['needle a', 'x', 'needle b']
    mount(fileA)
    let unregister = registerFindVirtualSource(scroller, { revealRow: () => {}, rows: fileA })
    const onResult = vi.fn()
    scope.tabIndex = -1
    scope.focus()
    expect(captureFindScope({}, { onResult })).toBe(scope)

    performScopedFind(scope, 'needle', { forward: true, findNext: false })
    expect(performScopedFind(scope, 'needle', { forward: true, findNext: true })).toEqual({
      count: 2,
      activeOrdinal: 2
    })

    // Scrolling the same file (same rows reference) keeps the position.
    mount(fileA)
    await flushMicrotasks()
    expect(onResult).toHaveBeenLastCalledWith({ count: 2, activeOrdinal: 2 })

    // Switch to another file / view with four matches: a new rows reference.
    const fileB = ['needle', 'needle', 'needle', 'needle']
    unregister()
    mount(fileB)
    unregister = registerFindVirtualSource(scroller, { revealRow: () => {}, rows: fileB })
    await flushMicrotasks()

    // The passive repaint carries no position over from file A…
    expect(onResult).toHaveBeenLastCalledWith({ count: 4, activeOrdinal: 0 })
    expect(activeFindHitsWithin(scroller)).toHaveLength(0)
    // …so Next lands on the first match, not on #3.
    expect(performScopedFind(scope, 'needle', { forward: true, findNext: true })).toEqual({
      count: 4,
      activeOrdinal: 1
    })

    // Same again stepping backwards: a fresh rows reference starts at the last.
    const fileC = [...fileB]
    unregister()
    mount(fileC)
    registerFindVirtualSource(scroller, { revealRow: () => {}, rows: fileC })
    expect(performScopedFind(scope, 'needle', { forward: false, findNext: true })).toEqual({
      count: 4,
      activeOrdinal: 4
    })
  })
})

async function flushMicrotasks(): Promise<void> {
  await new Promise(resolve => setTimeout(resolve, 0))
}

describe('repeat ⌘F re-resolves the scope (recaptureFindScope)', () => {
  function plantPreviewZone(html: string): HTMLElement {
    const zone = document.createElement('div')
    zone.setAttribute('data-tree-group', 'preview-zone')
    zone.innerHTML = `<div data-find-scope="preview" tabindex="-1">${html}</div>`
    document.body.appendChild(zone)

    return zone.querySelector<HTMLElement>('[data-find-scope="preview"]')!
  }

  it('moves highlights, marker and watcher to the newly focused pane and re-runs the query', async () => {
    const chat = plantSurface('chat', '<p>needle</p><textarea></textarea>')
    const preview = plantPreviewZone('<p>needle one</p><p>needle two</p>')

    chat.querySelector('textarea')!.focus()
    captureFindScope({}, { onResult: vi.fn() })
    performScopedFind(chat, 'needle', { forward: true, findNext: false })

    preview.focus()
    const moved = recaptureFindScope({}, 'needle')

    expect(moved?.root).toBe(preview)
    expect(moved?.result).toEqual({ count: 2, activeOrdinal: 1 })
    expect(findHitsWithin(chat)).toHaveLength(0)
    expect(chat.hasAttribute('data-find-root')).toBe(false)
    expect(preview.hasAttribute('data-find-root')).toBe(true)
    expect(currentFindScope()).toBe(preview)

    // The old pane's watcher is detached: a chat re-render repaints nothing.
    chat.querySelector('p')!.innerHTML = 'needle again'
    await flushMicrotasks()
    expect(findHitsWithin(chat)).toHaveLength(0)
  })

  it('leaves the query, highlights and watcher alone when the scope did not change', () => {
    const chat = plantSurface('chat', '<p>needle needle</p><textarea></textarea>')

    chat.querySelector('textarea')!.focus()
    captureFindScope()
    performScopedFind(chat, 'needle', { forward: true, findNext: false })
    performScopedFind(chat, 'needle', { forward: true, findNext: true })
    const marks = [...findHitsWithin(chat)]

    expect(recaptureFindScope({}, 'needle')).toBeNull()
    expect([...findHitsWithin(chat)]).toEqual(marks)
    expect(activeFindHitsWithin(chat)).toHaveLength(1)
    expect(activeFindHitsWithin(chat)[0]!.toString()).toBe(marks[1]!.toString())
  })
})

describe('open bar refreshes passively when the view changes', () => {
  function plantZone(groupId = 'preview-zone'): HTMLElement {
    const zone = document.createElement('div')
    zone.setAttribute('data-tree-group', groupId)
    document.body.appendChild(zone)

    return zone
  }

  function previewRoot(html: string): HTMLElement {
    const root = document.createElement('div')
    root.setAttribute('data-find-scope', 'preview')
    root.tabIndex = -1
    root.innerHTML = html

    return root
  }

  it('reload: shows 0/0 while loading, then repaints and publishes the new root without input', async () => {
    const zone = plantZone()
    const first = previewRoot('<p>needle</p>')
    zone.appendChild(first)
    first.focus()
    const onResult = vi.fn()
    const onRetarget = vi.fn()
    captureFindScope({}, { onResult, onRetarget })
    expect(performScopedFind(first, 'needle', { forward: true, findNext: false })).toEqual({
      count: 1,
      activeOrdinal: 1
    })

    // Watched reload: the root is replaced by a loader…
    zone.innerHTML = '<div class="loader">Loading…</div>'
    await flushMicrotasks()
    expect(onResult).toHaveBeenLastCalledWith({ count: 0, activeOrdinal: 0 })

    // …then a new root mounts with two matches.
    const second = previewRoot('<p>needle</p><p>needle</p>')
    zone.replaceChildren(second)
    await flushMicrotasks()

    expect(onResult).toHaveBeenLastCalledWith({ count: 2, activeOrdinal: 1 })
    expect(onRetarget).toHaveBeenLastCalledWith(second)
    expect(findHitsWithin(second)).toHaveLength(2)
    expect(activeFindHitsWithin(second)).not.toHaveLength(0)

    // Close disconnects everything: later swaps repaint nothing.
    releaseFindScope()
    onResult.mockClear()
    zone.replaceChildren(previewRoot('<p>needle</p>'))
    await flushMicrotasks()
    expect(findHitsWithin(zone)).toHaveLength(0)
    expect(onResult).not.toHaveBeenCalled()
  })

  it('tab switch: follows the kept-alive preview that becomes visible in the zone', async () => {
    const zone = plantZone()
    const tabA = previewRoot('<p>needle</p>')
    const tabB = previewRoot('<p>needle</p><p>needle</p><p>needle</p>')
    tabB.setAttribute('data-pane-hidden', '')
    zone.append(tabA, tabB)
    tabA.focus()
    const onResult = vi.fn()
    const onRetarget = vi.fn()
    captureFindScope({}, { onResult, onRetarget })
    performScopedFind(tabA, 'needle', { forward: true, findNext: false })

    tabA.setAttribute('data-pane-hidden', '')
    tabB.removeAttribute('data-pane-hidden')
    await flushMicrotasks()

    expect(onRetarget).toHaveBeenLastCalledWith(tabB)
    expect(onResult).toHaveBeenLastCalledWith({ count: 3, activeOrdinal: 1 })
    expect(findHitsWithin(tabA)).toHaveLength(0)
    expect(findHitsWithin(tabB)).toHaveLength(3)
  })

  it('keeps a zero-result query live: a view that has the text lights up passively', async () => {
    const zone = plantZone()
    const rendered = previewRoot('<p>nothing here</p>')
    zone.appendChild(rendered)
    rendered.focus()
    const onResult = vi.fn()
    captureFindScope({}, { onResult })
    expect(performScopedFind(rendered, 'needle', { forward: true, findNext: false }).count).toBe(0)

    // Rendered → Source mounts a new root that contains the text.
    const source = previewRoot('<pre>a needle</pre>')
    zone.replaceChildren(source)
    await flushMicrotasks()

    expect(onResult).toHaveBeenLastCalledWith({ count: 1, activeOrdinal: 0 })
    expect(findHitsWithin(source)).toHaveLength(1)

    // Content that streams in later inside the scope is picked up too.
    source.insertAdjacentHTML('beforeend', '<p>needle</p>')
    await flushMicrotasks()
    expect(onResult).toHaveBeenLastCalledWith({ count: 2, activeOrdinal: 0 })
  })

  it('re-publishes the count when a render only removes matches', async () => {
    const surface = plantSurface('surface', '<p>needle</p><p id="gone">needle</p>')
    const onResult = vi.fn()
    captureFindScope({}, { onResult })
    performScopedFind(surface, 'needle', { forward: true, findNext: false })

    surface.querySelector('#gone')!.remove()
    await flushMicrotasks()

    expect(onResult).toHaveBeenLastCalledWith({ count: 1, activeOrdinal: 1 })
  })

  it('new windowed rows registering in the same root refresh the count without scrolling', async () => {
    const zone = plantZone()
    const root = previewRoot('')
    const scroller = document.createElement('div')
    root.appendChild(scroller)
    zone.appendChild(root)
    root.focus()

    const rowsA = ['needle']
    scroller.innerHTML = '<span data-find-row="0">needle</span>'
    const unregister = registerFindVirtualSource(scroller, { revealRow: () => {}, rows: rowsA })
    const onResult = vi.fn()
    captureFindScope({}, { onResult })
    performScopedFind(root, 'needle', { forward: true, findNext: false })

    // The agent saved the file: same scroller, new rows (needle now off-window).
    const reveal = vi.fn()
    const rowsB = ['needle', ...Array.from({ length: 50 }, () => 'x'), 'needle']
    unregister()
    registerFindVirtualSource(scroller, { revealRow: reveal, rows: rowsB })
    await flushMicrotasks()

    expect(onResult).toHaveBeenLastCalledWith({ count: 2, activeOrdinal: 0 })
    expect(reveal).not.toHaveBeenCalled()
  })
})

describe('scope lifecycle', () => {
  it('releaseFindScope unwraps every highlight and clears the scope marker', () => {
    const surface = plantSurface('surface', '<p>needle in a haystack</p>')
    captureFindScope()
    performScopedFind(surface, 'needle', { forward: true, findNext: false })
    expect(findHitsWithin(surface).length).toBe(1)

    releaseFindScope()

    expect(findHitsWithin(surface).length).toBe(0)
    expect(surface.querySelector('[data-find-root]')).toBeNull()
    expect(currentFindScope()).toBeNull()
    // Original text restored.
    expect(surface.querySelector('p')?.textContent).toBe('needle in a haystack')
  })

  it('re-targets the scope to the foreground surface after a keep-alive flip hides the captured one', () => {
    // Regression (#81726): the bar stays open across a tab flip (the route
    // doesn't change, so the FindBar's pathname cleanup never runs). The
    // captured surface's pane layer goes `data-pane-hidden` and the flipped-
    // to surface is left unmarked — currentFindScope must re-resolve to the
    // new foreground surface instead of going dead (0/0 forever).
    const a = plantSurface('a', '<p>needle in A</p>')
    const b = plantSurface('b', '<p>needle in B</p>')

    captureFindScope()
    expect(currentFindScope()).toBe(a)
    expect(a.hasAttribute('data-find-root')).toBe(true)

    // Keep-alive tab flip: A's pane layer hides, B becomes the foreground.
    a.setAttribute('data-pane-hidden', '')

    const scope = currentFindScope()

    // The scope re-targeted to B and the marker moved with it.
    expect(scope).toBe(b)
    expect(b.hasAttribute('data-find-root')).toBe(true)
    expect(a.hasAttribute('data-find-root')).toBe(false)

    // The walker searches the new surface — and the old one is left clean.
    const result = performScopedFind(scope!, 'needle', { forward: true, findNext: false })
    expect(result.count).toBe(1)
    expect(findHitsWithin(b).length).toBe(1)
    expect(findHitsWithin(a).length).toBe(0)
  })

  it('re-targeting to a non-chat pane resolves to no scope (nothing on screen is a view)', () => {
    // The user flipped to a pane that isn't a chat surface — nothing to
    // search, matching the existing "no chat surface" contract. A later flip
    // back to a visible surface re-targets again.
    const a = plantSurface('a', 'needle')
    captureFindScope()

    a.setAttribute('data-pane-hidden', '')

    expect(currentFindScope()).toBeNull()
  })
})

describe('scoped find survives React re-render', () => {
  // The transcript is React-owned: assistant answers stream, and a new message
  // is appended whenever the assistant replies. React doesn't know about the
  // `<mark>`s we insert, so a render that re-allocates a region detaches its
  // marks. The scope watcher (MutationObserver) must re-wrap after the render
  // commits. jsdom delivers observer callbacks + our queueMicrotask re-apply
  // as microtasks, so awaiting a macrotask drains them all.
  async function flushAll(): Promise<void> {
    await new Promise(resolve => setTimeout(resolve, 0))
  }

  it('re-wraps content React re-allocated, keeping the active position', async () => {
    const surface = plantSurface('surface', '<p>needle hay needle</p>')
    captureFindScope()
    performScopedFind(surface, 'needle', { forward: true, findNext: false })
    expect(findHitsWithin(surface).length).toBe(2)

    // Step onto match #2, then mock a React re-render that rebuilds the
    // paragraph (destroying our marks) while the matching text remains.
    performScopedFind(surface, 'needle', { forward: true, findNext: true })
    expect(activeFindHitTexts(surface).join('')).toBe('needle')
    const activeSecond = activeFindRange(surface)!
    expect(activeSecond.startOffset).toBe(11)

    surface.querySelector('p')!.innerHTML = 'needle hay needle'
    await flushAll()

    // Marks restored, and the active mark is still the second match.
    expect(findHitsWithin(surface).length).toBe(2)
    expect(activeFindHitsWithin(surface).length).toBe(1)
    expect(activeFindHitTexts(surface)).toEqual(['needle'])
    expect(surface.querySelector('p')!.textContent).toBe('needle hay needle')
  })

  it('keeps existing highlights and wraps a newly appended message', async () => {
    // The task's target scenario: the bar is open with highlights, then the
    // assistant appends a NEW message while the list stays mounted. Existing
    // highlights must persist and the appended content must not be broken.
    const surface = plantSurface('surface', '<p>needle in the first message</p>')
    captureFindScope()
    performScopedFind(surface, 'needle', { forward: true, findNext: false })
    expect(findHitsWithin(surface).length).toBe(1)

    // React appends a new message block.
    const next = document.createElement('div')
    next.innerHTML = 'second message needle'
    surface.appendChild(next)
    await flushAll()

    // The first highlight survived the append AND the new match was wrapped
    // too — nothing clobbered, nothing lost.
    const marks = findHitsWithin(surface)
    expect(marks.length).toBe(2)
    expect(surface.querySelector('p')!.textContent).toBe('needle in the first message')
    expect(next.textContent).toBe('second message needle')
  })

  it('does NOT re-wrap when React touched a region with no unmarked match', async () => {
    const surface = plantSurface('surface', '<p>needle needle</p>')
    captureFindScope()
    performScopedFind(surface, 'needle', { forward: true, findNext: false })
    expect(findHitsWithin(surface).length).toBe(2)

    const before = [...findHitsWithin(surface)]
    // React re-renders a paragraph that doesn't match the query — the marks
    // are untouched and must not be rebuilt.
    surface.insertAdjacentHTML('beforeend', '<p>irrelevant</p>')
    await flushAll()

    const after = [...findHitsWithin(surface)]
    expect(after.map(range => range.toString())).toEqual(before.map(range => range.toString()))
  })

  it('searches a typeahead that clears and re-runs still tears the watcher down', async () => {
    const surface = plantSurface('surface', '<p>needle</p>')
    captureFindScope()
    performScopedFind(surface, 'needle', { forward: true, findNext: false })
    expect(findHitsWithin(surface).length).toBe(1)

    // Clearing the query tears down the watcher; a later React write that
    // would normally re-wrap must NOT resurrect highlights (the bar closed).
    performScopedFind(surface, '', { forward: true, findNext: false })
    surface.querySelector('p')!.innerHTML = 'needle again'
    await flushAll()

    expect(findHitsWithin(surface).length).toBe(0)
    expect(surface.querySelector('p')!.textContent).toBe('needle again')
  })

  it('releaseFindScope detaches the watcher so no write can re-highlight', async () => {
    const surface = plantSurface('surface', '<p>needle</p>')
    captureFindScope()
    performScopedFind(surface, 'needle', { forward: true, findNext: false })
    expect(findHitsWithin(surface).length).toBe(1)

    releaseFindScope()
    surface.querySelector('p')!.innerHTML = 'needle needle'
    await flushAll()

    expect(findHitsWithin(surface).length).toBe(0)
  })
})

describe('CSS highlight engine contracts', () => {
  it('searches without changing transcript nodes, attributes or caret selection', () => {
    const surface = plantSurface(
      'surface',
      '<p>alpha <strong>needle</strong> needle</p><textarea>needle draft</textarea>'
    )
    const textarea = surface.querySelector('textarea')!
    textarea.focus()
    textarea.setSelectionRange(1, 3)
    const before = surface.innerHTML
    const nodes = [...surface.querySelectorAll('*')]

    expect(performScopedFind(surface, 'needle', { forward: true, findNext: false }).count).toBe(2)
    expect(surface.innerHTML).toBe(before)
    expect([...surface.querySelectorAll('*')]).toEqual(nodes)
    expect(findHitTextsWithin(surface)).toEqual(['needle', 'needle'])
    expect(document.activeElement).toBe(textarea)
    expect([textarea.selectionStart, textarea.selectionEnd]).toEqual([1, 3])
  })

  it('names the color styles and keeps the active entry registered last', () => {
    const surface = plantSurface('surface', '<p>needle needle</p>')
    performScopedFind(surface, 'needle', { forward: true, findNext: false })
    expect(activeFindHitTexts(surface)).toEqual(['needle'])
    expect([...((globalThis.CSS as any).highlights as Map<string, unknown>).keys()].at(-1)).toBe('hermes-find-active')
    expect(document.querySelector('mark.find-hit')).toBeNull()
  })

  it('keeps a real Tashkeel query and captures the first match streamed after a zero result', async () => {
    const surface = plantSurface('surface', '<p>no content</p>')
    captureFindScope({}, { onResult: vi.fn() })
    expect(performScopedFind(surface, 'needle', { forward: true, findNext: false }).count).toBe(0)
    surface.innerHTML = '<p>İstanbul needle</p>'
    await new Promise(resolve => setTimeout(resolve, 0))
    expect(findHitTextsWithin(surface)).toEqual(['needle'])
  })
})
