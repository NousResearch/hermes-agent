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
  captureFindScope,
  currentFindScope,
  performScopedFind,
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
    expect(surface.querySelectorAll('mark.find-hit').length).toBe(3)
    // The first <mark> carries the active marker.
    expect(surface.querySelectorAll('mark.find-hit[data-find-active]').length).toBe(1)
  })

  it('returns zero counts when the query has no matches and leaves the DOM untouched', () => {
    const surface = plantSurface('surface', '<p>hello world</p>')

    const result = performScopedFind(surface, 'nothing', { forward: true, findNext: false })

    expect(result).toEqual({ count: 0, activeOrdinal: 0 })
    expect(surface.querySelectorAll('mark.find-hit').length).toBe(0)
    expect(surface.querySelector('p')?.textContent).toBe('hello world')
  })

  it('clears highlights and zeroes the counter when the query is empty', () => {
    const surface = plantSurface('surface', '<p>needle in a haystack</p>')
    performScopedFind(surface, 'needle', { forward: true, findNext: false })
    expect(surface.querySelectorAll('mark.find-hit').length).toBe(1)

    const result = performScopedFind(surface, '', { forward: true, findNext: false })

    expect(result).toEqual({ count: 0, activeOrdinal: 0 })
    expect(surface.querySelectorAll('mark.find-hit').length).toBe(0)
    // Original text restored.
    expect(surface.querySelector('p')?.textContent).toBe('needle in a haystack')
  })

  it('advances the active mark on findNext and walks back on findPrevious', () => {
    const surface = plantSurface('surface', '<p>a a a a</p>')
    performScopedFind(surface, 'a', { forward: true, findNext: false })

    const first = surface.querySelectorAll('mark.find-hit')
    expect(first.length).toBe(4)
    expect(first[0].hasAttribute('data-find-active')).toBe(true)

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

    const before = [...surface.querySelectorAll('mark.find-hit')]
    const result = performScopedFind(surface, 'hermes', { forward: true, findNext: true })

    const after = [...surface.querySelectorAll('mark.find-hit')]
    expect(after.length).toBe(before.length)
    expect(after.every(el => before.includes(el))).toBe(true)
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
    const marks = [...surface.querySelectorAll('mark.find-hit')]
    expect(marks.length).toBe(2)
    expect(marks.every(mark => mark.textContent.toLowerCase() === 'hermes')).toBe(true)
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
    expect(surface.querySelectorAll('mark.find-hit').length).toBe(2)
  })

  it('re-wraps when the query changes (marks are not reused across queries)', () => {
    const surface = plantSurface('surface', '<p>alpha beta alpha</p>')
    performScopedFind(surface, 'alpha', { forward: true, findNext: false })
    expect(surface.querySelectorAll('mark.find-hit').length).toBe(2)

    performScopedFind(surface, 'beta', { forward: true, findNext: false })

    // The alpha marks are gone; the beta mark is wrapped.
    expect(surface.querySelectorAll('mark.find-hit').length).toBe(1)
    expect(surface.querySelector('mark.find-hit')?.textContent).toBe('beta')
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
    expect(surface.querySelectorAll('mark.find-hit').length).toBe(1)
    // The mark lives inside the <p>, not inside the search overlay.
    expect(surface.querySelector('mark.find-hit')?.closest('p')).toBeTruthy()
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
    expect(surface.querySelector('mark.find-hit')?.textContent).toBe('needle')
  })

  it('keeps searching sibling subtrees after a fully-consumed text node', () => {
    // Regression (#81778 review): a text node that was entirely consumed by
    // a match used to null the walker's `current`, terminating the sibling
    // traversal — `<div>needle<span>needle</span></div>` only matched the
    // first occurrence. The sibling subtree must still be searched.
    const surface = plantSurface('surface', '<div>needle<span>needle</span></div><p>needle</p>')

    const result = performScopedFind(surface, 'needle', { forward: true, findNext: false })

    expect(result.count).toBe(3)
    expect(surface.querySelectorAll('mark.find-hit').length).toBe(3)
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
    const marks = [...surface.querySelectorAll('mark.find-hit')]
    expect(marks.map(mark => mark.textContent)).toEqual(['const', ' ', 'value'])
    expect(marks.every(mark => mark.hasAttribute('data-find-active'))).toBe(true)
    expect(marks.filter(mark => mark.hasAttribute('data-find-cont'))).toHaveLength(2)

    releaseFindScope()
    surface.setAttribute('data-find-root', '')
    releaseFindScope()
    expect(surface.querySelector('mark')).toBeNull()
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
    const active = [...surface.querySelectorAll('mark[data-find-active]')].map(mark => mark.textContent)
    expect(active).toEqual(['nee', 'dle'])
    expect(performScopedFind(surface, 'needle', { forward: false, findNext: true })).toEqual({
      count: 3,
      activeOrdinal: 1
    })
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
    const active = [...body.querySelectorAll('mark[data-find-active]')]
    expect(active.map(mark => mark.textContent).join('')).toBe('const value')
    expect(active[0]!.closest('[data-find-row]')!.getAttribute('data-find-row')).toBe('1800')
    // The FIRST occurrence on that row is the active one.
    const rowMarks = markTexts(body.querySelector('[data-find-row="1800"]')!)
    expect(rowMarks).toEqual(['const', ' ', 'value', 'const', ' ', 'value'])
    expect(body.querySelector('[data-find-row="1800"] mark')!.hasAttribute('data-find-active')).toBe(true)

    expect(performScopedFind(scope, 'const value', { forward: true, findNext: true }).activeOrdinal).toBe(3)
    // The SECOND occurrence on row 1800 is now the active one.
    const row1800 = [...body.querySelectorAll('[data-find-row="1800"] mark')]
    expect(row1800.map(mark => mark.hasAttribute('data-find-active'))).toEqual([false, false, false, true, true, true])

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
    expect(gutter.querySelector('mark')).toBeNull()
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
    expect(scroller.querySelector('mark[data-find-active]')!.closest('.line')!.textContent).toBe('needle delta')
  })
})

function markTexts(root: Element): string[] {
  return [...root.querySelectorAll('mark.find-hit')].map(mark => mark.textContent)
}

describe('scope lifecycle', () => {
  it('releaseFindScope unwraps every highlight and clears the scope marker', () => {
    const surface = plantSurface('surface', '<p>needle in a haystack</p>')
    captureFindScope()
    performScopedFind(surface, 'needle', { forward: true, findNext: false })
    expect(surface.querySelectorAll('mark.find-hit').length).toBe(1)

    releaseFindScope()

    expect(surface.querySelectorAll('mark.find-hit').length).toBe(0)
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
    expect(b.querySelectorAll('mark.find-hit').length).toBe(1)
    expect(a.querySelectorAll('mark.find-hit').length).toBe(0)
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
    expect(surface.querySelectorAll('mark.find-hit').length).toBe(2)

    // Step onto match #2, then mock a React re-render that rebuilds the
    // paragraph (destroying our marks) while the matching text remains.
    performScopedFind(surface, 'needle', { forward: true, findNext: true })
    expect(surface.querySelectorAll('mark.find-hit[data-find-active]')[0]).toBe(
      surface.querySelectorAll('mark.find-hit')[1]
    )

    surface.querySelector('p')!.innerHTML = 'needle hay needle'
    await flushAll()

    // Marks restored, and the active mark is still the second match.
    expect(surface.querySelectorAll('mark.find-hit').length).toBe(2)
    expect(surface.querySelectorAll('mark.find-hit[data-find-active]').length).toBe(1)
    expect(surface.querySelectorAll('mark.find-hit[data-find-active]')[0]).toBe(
      surface.querySelectorAll('mark.find-hit')[1]
    )
    expect(surface.querySelector('p')!.textContent).toBe('needle hay needle')
  })

  it('keeps existing highlights and wraps a newly appended message', async () => {
    // The task's target scenario: the bar is open with highlights, then the
    // assistant appends a NEW message while the list stays mounted. Existing
    // highlights must persist and the appended content must not be broken.
    const surface = plantSurface('surface', '<p>needle in the first message</p>')
    captureFindScope()
    performScopedFind(surface, 'needle', { forward: true, findNext: false })
    expect(surface.querySelectorAll('mark.find-hit').length).toBe(1)

    // React appends a new message block.
    const next = document.createElement('div')
    next.innerHTML = 'second message needle'
    surface.appendChild(next)
    await flushAll()

    // The first highlight survived the append AND the new match was wrapped
    // too — nothing clobbered, nothing lost.
    const marks = surface.querySelectorAll('mark.find-hit')
    expect(marks.length).toBe(2)
    expect(surface.querySelector('p')!.textContent).toBe('needle in the first message')
    expect(next.textContent).toBe('second message needle')
  })

  it('does NOT re-wrap when React touched a region with no unmarked match', async () => {
    const surface = plantSurface('surface', '<p>needle needle</p>')
    captureFindScope()
    performScopedFind(surface, 'needle', { forward: true, findNext: false })
    expect(surface.querySelectorAll('mark.find-hit').length).toBe(2)

    const before = [...surface.querySelectorAll('mark.find-hit')]
    // React re-renders a paragraph that doesn't match the query — the marks
    // are untouched and must not be rebuilt.
    surface.insertAdjacentHTML('beforeend', '<p>irrelevant</p>')
    await flushAll()

    const after = [...surface.querySelectorAll('mark.find-hit')]
    expect(after.length).toBe(before.length)
    expect(after.every(mark => before.includes(mark))).toBe(true)
  })

  it('searches a typeahead that clears and re-runs still tears the watcher down', async () => {
    const surface = plantSurface('surface', '<p>needle</p>')
    captureFindScope()
    performScopedFind(surface, 'needle', { forward: true, findNext: false })
    expect(surface.querySelectorAll('mark.find-hit').length).toBe(1)

    // Clearing the query tears down the watcher; a later React write that
    // would normally re-wrap must NOT resurrect highlights (the bar closed).
    performScopedFind(surface, '', { forward: true, findNext: false })
    surface.querySelector('p')!.innerHTML = 'needle again'
    await flushAll()

    expect(surface.querySelectorAll('mark.find-hit').length).toBe(0)
    expect(surface.querySelector('p')!.textContent).toBe('needle again')
  })

  it('releaseFindScope detaches the watcher so no write can re-highlight', async () => {
    const surface = plantSurface('surface', '<p>needle</p>')
    captureFindScope()
    performScopedFind(surface, 'needle', { forward: true, findNext: false })
    expect(surface.querySelectorAll('mark.find-hit').length).toBe(1)

    releaseFindScope()
    surface.querySelector('p')!.innerHTML = 'needle needle'
    await flushAll()

    expect(surface.querySelectorAll('mark.find-hit').length).toBe(0)
  })
})
