// @vitest-environment jsdom
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

import { stubThreadEnvironment } from '@/components/assistant-ui/test-utils'
import { TIMELINE_REVEAL_EVENT, type TimelineRevealRequest } from '@/components/assistant-ui/thread/timeline-data'

import { revealMessageByRowId } from './jump-to-message'

stubThreadEnvironment()

// jsdom implements neither of these; the long-jump path drives them on the scroll
// chain, so without the stubs it throws `scrollIntoView is not a function` and the
// whole reveal promise rejects before it can re-aim.
// jsdom implements none of the scroll APIs the long-jump path drives, and the
// tests measure "did it aim" by counting scrollTop writes — so the polyfills have
// to go through scrollTop instead of being empty no-ops.
HTMLElement.prototype.scrollIntoView = function scrollIntoViewStub() {
  this.scrollTop = this.scrollTop
}
Element.prototype.scrollBy = function scrollByStub(_x?: number | ScrollToOptions, y?: number) {
  const dy = typeof y === 'number' ? y : 0

  this.scrollTop = this.scrollTop + dy
}

interface Surface {
  surface: HTMLElement
  viewport: HTMLElement
}

/** jsdom reports every element as invisible: give the surface/viewport checks a
 *  real box so `candidateViewports` sees them the way the app does. */
beforeAll(() => {
  vi.stubGlobal('matchMedia', (query: string) => ({
    addEventListener() {},
    addListener() {},
    dispatchEvent: () => false,
    matches: false,
    media: query,
    onchange: null,
    removeEventListener() {},
    removeListener() {}
  }))
  Object.defineProperty(HTMLElement.prototype, 'offsetParent', {
    configurable: true,
    get() {
      return this.parentElement ?? document.body
    }
  })

  HTMLElement.prototype.getClientRects = function getClientRects() {
    return [{ height: 1, width: 1 } as unknown as DOMRect] as unknown as DOMRectList
  }
})

afterEach(() => {
  document.body.innerHTML = ''
})

function mountSurface(anchor: string, storedId: string | null, unfocused = false): Surface {
  const surface = document.createElement('div')

  surface.setAttribute('data-session-anchor', anchor)

  if (storedId) {
    surface.dataset.sessionStoredId = storedId
  }

  if (unfocused) {
    surface.setAttribute('data-chat-unfocused', '')
  }

  const viewport = document.createElement('div')

  viewport.setAttribute('data-slot', 'aui_thread-viewport')
  surface.appendChild(viewport)
  document.body.appendChild(surface)

  return { surface, viewport }
}

/** Records what each viewport was asked to reveal and answers through a caller
 *  supplied policy (`null` = leave the request pending, like a hung page load). */
function answer(viewport: HTMLElement, rows: number[], policy: (rowId: number) => boolean) {
  viewport.addEventListener(TIMELINE_REVEAL_EVENT, event => {
    const detail = (event as CustomEvent<TimelineRevealRequest>).detail
    const rowId = detail.rowId ?? Number(detail.id.slice(8))

    rows.push(rowId)

    if (!policy(rowId)) {
      return
    }

    const node = document.createElement('div')
    const turn = document.createElement('div')

    node.dataset.messageId = `m-${rowId}`
    turn.setAttribute('data-slot', 'aui_turn-pair')
    node.appendChild(turn)
    viewport.appendChild(node)
    detail.complete(`m-${rowId}`)
  })
}

const wait = (ms: number) => new Promise<void>(resolve => window.setTimeout(resolve, ms))

describe('revealMessageByRowId', () => {
  it('only asks the surface that shows the session', async () => {
    const workspace = mountSurface('workspace', 'session-a')
    const tile = mountSurface('session-tile:session-b', 'session-b', true)
    const workspaceRows: number[] = []
    const tileRows: number[] = []

    answer(workspace.viewport, workspaceRows, () => true)
    answer(tile.viewport, tileRows, () => true)

    await expect(revealMessageByRowId(42, { sessionId: 'session-b', timeoutMs: 1500 })).resolves.toBe(true)

    // A kept-alive pane showing another session must never page-load around a
    // row id it does not own.
    expect(workspaceRows).toEqual([])
    expect(tileRows).toEqual([42])
  })

  it('never asks a surface that shows a different session', async () => {
    const workspace = mountSurface('workspace', 'session-a')
    const workspaceRows: number[] = []

    answer(workspace.viewport, workspaceRows, () => true)

    // The click opens session-b; the workspace still shows session-a until the
    // navigation lands. Paging it around a row id it does not own is the wrong
    // transcript reading another session's window.
    await expect(revealMessageByRowId(42, { sessionId: 'session-b', timeoutMs: 600 })).resolves.toBe(false)
    expect(workspaceRows).toEqual([])
  })

  it('aborts the previous jump while it is still waiting', async () => {
    const { viewport } = mountSurface('workspace', 'session-a')
    const signals: AbortSignal[] = []

    viewport.addEventListener(TIMELINE_REVEAL_EVENT, event => {
      const detail = (event as CustomEvent<TimelineRevealRequest>).detail

      signals.push(detail.signal)

      if (detail.rowId !== 2) {
        return
      }

      const node = document.createElement('div')

      node.dataset.messageId = 'm-2'
      viewport.appendChild(node)
      detail.complete('m-2')
    })

    const first = revealMessageByRowId(1, { sessionId: 'session-a', timeoutMs: 5000 })

    await wait(120)

    const second = revealMessageByRowId(2, { sessionId: 'session-a', timeoutMs: 2000 })

    await expect(second).resolves.toBe(true)

    // A live request on the same surface must be cancelled the moment the newer
    // click lands — not left to time out (and re-dispatch over the newer jump).
    expect(signals[0]?.aborted).toBe(true)
    await expect(first).resolves.toBe(false)
  })

  it('lands the newest click instead of the one still retrying', async () => {
    const { viewport } = mountSurface('workspace', 'session-a')
    const rows: number[] = []

    // Row 1 never answers (its page load hangs); row 2 lands.
    answer(viewport, rows, rowId => rowId === 2)

    const first = revealMessageByRowId(1, { sessionId: 'session-a', timeoutMs: 4000 })

    await wait(120)

    const second = revealMessageByRowId(2, { sessionId: 'session-a', timeoutMs: 4000 })

    await expect(second).resolves.toBe(true)
    await expect(first).resolves.toBe(false)

    // The superseded jump must stop asking: a zombie loop re-dispatching here is
    // what pulled the view onto the previous row.
    const askedForFirst = rows.filter(rowId => rowId === 1).length

    await wait(300)
    expect(rows.filter(rowId => rowId === 1).length).toBe(askedForFirst)
    expect(askedForFirst).toBe(1)
  })

  it('asks a surface that cannot mount the row at most twice', async () => {
    const { viewport } = mountSurface('workspace', 'session-a')
    const rows: number[] = []

    answer(viewport, rows, () => false)

    await expect(revealMessageByRowId(7, { sessionId: 'session-a', timeoutMs: 1200 })).resolves.toBe(false)
    expect(rows.length).toBeLessThanOrEqual(2)
  })

  it('marks the query term inside the landed turn', async () => {
    const { viewport } = mountSurface('workspace', 'session-a')
    const rows: number[] = []

    viewport.addEventListener(TIMELINE_REVEAL_EVENT, event => {
      const detail = (event as CustomEvent<TimelineRevealRequest>).detail
      const turn = document.createElement('div')
      const prompt = document.createElement('div')
      const answer = document.createElement('p')

      rows.push(detail.rowId ?? 0)
      turn.setAttribute('data-slot', 'aui_turn-pair')
      prompt.dataset.messageId = 'p-1'
      prompt.textContent = '帮我看看 TCCS 的层厚'
      answer.textContent = 'TCCS 的层厚受孔径限制'
      turn.appendChild(prompt)
      turn.appendChild(answer)
      viewport.appendChild(turn)
      detail.complete('p-1')
    })

    await expect(
      revealMessageByRowId(42, { role: 'assistant', sessionId: 'session-a', terms: ['TCCS'], timeoutMs: 1500 })
    ).resolves.toBe(true)

    const marks = [...document.querySelectorAll('mark.search-hit-term')]

    // The landed turn carries the term twice (prompt echo + answer). Both are
    // marked; the assistant hit must be readable on screen, not just the anchor.
    expect(rows).toEqual([42])
    expect(marks).toHaveLength(2)
    expect(marks.some(mark => mark.closest('p'))).toBe(true)
  })

  it('waits for the session to mount its surface before revealing', async () => {
    const pending = revealMessageByRowId(9, { sessionId: 'session-c', timeoutMs: 3000 })

    await wait(150)

    const tile = mountSurface('session-tile:session-c', 'session-c')
    const rows: number[] = []

    answer(tile.viewport, rows, () => true)

    await expect(pending).resolves.toBe(true)
    expect(rows).toEqual([9])
  })

  it('re-aims when late layout moves the already-reported mark', async () => {
    const { viewport } = mountSurface('workspace', 'session-a')

    viewport.addEventListener(TIMELINE_REVEAL_EVENT, event => {
      const detail = (event as CustomEvent<TimelineRevealRequest>).detail
      const turn = document.createElement('div')
      const prompt = document.createElement('div')
      const answer = document.createElement('p')

      turn.setAttribute('data-slot', 'aui_turn-pair')
      prompt.dataset.messageId = 'p-1'
      prompt.textContent = '脉络丛问题'
      answer.textContent = '脉络丛答案'
      turn.appendChild(prompt)
      turn.appendChild(answer)
      viewport.appendChild(turn)
      detail.complete('p-1')
    })

    // jsdom has no layout, so geometry is scripted: the mark starts one viewport
    // below the fold, and "late layout" moves it further down mid-jump. rAF is
    // replaced with a manual frame queue so the aim's eased scroll actually
    // advances (the file-level stub only fires frames on real timers).
    const markTop = { value: 1000 }

    const rect = (top: number, height: number) =>
      ({ bottom: top + height, height, top } as unknown as DOMRect)

    const nativeGbcr = Element.prototype.getBoundingClientRect

    Element.prototype.getBoundingClientRect = function (this: HTMLElement) {
      if (this.tagName === 'MARK') {
        return rect(markTop.value, 16)
      }

      if (this === viewport) {
        return rect(0, 768)
      }

      return nativeGbcr.call(this)
    }

    const nativeRaf = window.requestAnimationFrame
    const nativeCaf = window.cancelAnimationFrame
    let frameNow = performance.now()
    let queue: FrameRequestCallback[] = []
    vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
      queue.push(callback)

      return queue.length
    })
    vi.stubGlobal('cancelAnimationFrame', () => undefined)

    const pump = (frames: number) => {
      for (let i = 0; i < frames; i++) {
        frameNow += 16
        const pending = queue

        queue = []

        for (const callback of pending) {
          callback(frameNow)
        }
      }
    }

    const pumpWhile = async (ms: number) => {
      const end = performance.now() + ms

      while (performance.now() < end) {
        pump(4)
        await wait(4)
      }
    }

    const writes: number[] = []
    let scrollTop = 0
    Object.defineProperty(viewport, 'scrollTop', {
      configurable: true,
      get: () => scrollTop,
      set: value => {
        scrollTop = value
        writes.push(1)
      }
    })

    try {
      const landed = revealMessageByRowId(42, {
        role: 'assistant',
        sessionId: 'session-a',
        terms: ['脉络丛'],
        timeoutMs: 6000
      })

      await pumpWhile(360)
      await expect(landed).resolves.toBe(true)

      const writesBeforeMove = writes.length

      expect(writesBeforeMove).toBeGreaterThan(0)

      // "Late layout" moves the mark after the first aims settled. The pass
      // series must re-report it so the view chases it — a jump that stops
      // aiming here parks the reader with the match off-screen.
      markTop.value = 1600
      await pumpWhile(2200)

      expect(writes.length).toBeGreaterThan(writesBeforeMove)
    } finally {
      Element.prototype.getBoundingClientRect = nativeGbcr
      vi.stubGlobal('requestAnimationFrame', nativeRaf)
      vi.stubGlobal('cancelAnimationFrame', nativeCaf)
    }
  })

  it('opens collapsed tool rows so a hidden match can be marked', async () => {
    const { viewport } = mountSurface('workspace', 'session-a')

    viewport.addEventListener(TIMELINE_REVEAL_EVENT, event => {
      const detail = (event as CustomEvent<TimelineRevealRequest>).detail
      const turn = document.createElement('div')
      const prompt = document.createElement('div')
      const block = document.createElement('div')
      const toggle = document.createElement('button')

      turn.setAttribute('data-slot', 'aui_turn-pair')
      prompt.dataset.messageId = 'p-1'
      prompt.textContent = '看看工具结果'
      block.setAttribute('data-slot', 'tool-block')
      // The payload mounts only when the disclosure opens — collapsed tool
      // output renders no text, so the match cannot be marked until then.
      toggle.setAttribute('aria-expanded', 'false')
      toggle.addEventListener('click', () => {
        toggle.setAttribute('aria-expanded', 'true')

        const payload = document.createElement('pre')

        payload.textContent = 'PATCH 脉络丛球标签锚点 → pos'
        block.appendChild(payload)
      })
      block.appendChild(toggle)
      turn.appendChild(prompt)
      turn.appendChild(block)
      viewport.appendChild(turn)
      detail.complete('p-1')
    })

    await expect(
      revealMessageByRowId(42, { role: 'tool', sessionId: 'session-a', terms: ['脉络丛'], timeoutMs: 6000 })
    ).resolves.toBe(true)

    // A later marking pass runs after the opened row's payload has mounted.
    await wait(1200)

    const marks = [...document.querySelectorAll('mark.search-hit-term')]

    expect(marks.map(mark => mark.textContent)).toContain('脉络丛')
  })

  it('caps a page-wide highlight instead of wrapping every occurrence', async () => {
    const { viewport } = mountSurface('workspace', 'session-a')
    const rows: number[] = []

    // The landed turn does NOT contain the term (an archived hit resolving to
    // the nearest prompt), but the rendered page around it holds 80 matches.
    viewport.addEventListener(TIMELINE_REVEAL_EVENT, event => {
      const detail = (event as CustomEvent<TimelineRevealRequest>).detail
      const turn = document.createElement('div')
      const prompt = document.createElement('div')

      rows.push(detail.rowId ?? 0)
      turn.setAttribute('data-slot', 'aui_turn-pair')
      prompt.dataset.messageId = 'p-1'
      prompt.textContent = '看看这一轮'
      turn.appendChild(prompt)
      viewport.appendChild(turn)
      detail.complete('p-1')
    })

    for (let i = 0; i < 80; i++) {
      const paragraph = document.createElement('p')

      paragraph.textContent = `脉络丛 出现 ${i}`
      viewport.appendChild(paragraph)
    }

    await expect(
      revealMessageByRowId(42, { sessionId: 'session-a', terms: ['脉络丛'], timeoutMs: 1500 })
    ).resolves.toBe(true)

    const marks = document.querySelectorAll('mark.search-hit-term')

    // The page-wide fallback must stay bounded: 80 marks on one click is the
    // churn that piled up into render-process crashes on repeated clicks.
    expect(marks.length).toBeGreaterThan(0)
    expect(marks.length).toBeLessThanOrEqual(50)
  })

  it('keeps the page-wide marks while later passes re-check a markless turn', async () => {
    const { viewport } = mountSurface('workspace', 'session-a')

    viewport.addEventListener(TIMELINE_REVEAL_EVENT, event => {
      const detail = (event as CustomEvent<TimelineRevealRequest>).detail
      const turn = document.createElement('div')
      const prompt = document.createElement('div')

      turn.setAttribute('data-slot', 'aui_turn-pair')
      prompt.dataset.messageId = 'p-1'
      prompt.textContent = '看看这一轮'
      turn.appendChild(prompt)
      viewport.appendChild(turn)
      detail.complete('p-1')
    })

    for (let i = 0; i < 3; i++) {
      const paragraph = document.createElement('p')

      paragraph.textContent = `脉络丛 出现 ${i}`
      viewport.appendChild(paragraph)
    }

    await expect(
      revealMessageByRowId(42, { sessionId: 'session-a', terms: ['脉络丛'], timeoutMs: 1500 })
    ).resolves.toBe(true)

    const first = document.querySelector('mark.search-hit-term')

    expect(first).not.toBeNull()

    // Passes 60/300/900ms re-run on a turn that still cannot hold the term:
    // re-marking would first WIPE the page marks and then re-wrap the page —
    // churn per pass, and the observed mark would be destroyed mid-read.
    await wait(700)

    expect(first?.isConnected).toBe(true)
    expect(document.querySelectorAll('mark.search-hit-term').length).toBeGreaterThan(0)
  })

  it('clears the previous jump\'s marks the moment a newer click starts', async () => {
    const { viewport } = mountSurface('workspace', 'session-a')

    viewport.addEventListener(TIMELINE_REVEAL_EVENT, event => {
      const detail = (event as CustomEvent<TimelineRevealRequest>).detail

      if (detail.rowId !== 42) {
        return // row 2 hangs, like a slow page load
      }

      const turn = document.createElement('div')
      const prompt = document.createElement('div')

      turn.setAttribute('data-slot', 'aui_turn-pair')
      prompt.dataset.messageId = 'p-42'
      prompt.textContent = '脉络丛 答案'
      turn.appendChild(prompt)
      viewport.appendChild(turn)
      detail.complete('p-42')
    })

    await expect(
      revealMessageByRowId(42, { sessionId: 'session-a', terms: ['脉络丛'], timeoutMs: 1500 })
    ).resolves.toBe(true)
    expect(document.querySelectorAll('mark.search-hit-term').length).toBeGreaterThan(0)

    const second = revealMessageByRowId(2, { sessionId: 'session-a', timeoutMs: 400 })

    // The newer click must not inherit the older jump's marks while its own
    // reveal is still pending: ten fast clicks would carry ten mark sets.
    await wait(60)
    expect(document.querySelectorAll('mark.search-hit-term')).toHaveLength(0)
    await expect(second).resolves.toBe(false)
  })
})
