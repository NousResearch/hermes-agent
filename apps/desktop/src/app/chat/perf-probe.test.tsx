// @vitest-environment jsdom
// The timing scenarios' page code (scripts/perf) executed against this probe, the way the harness runs it
// through CDP in a production perf renderer (`--spawn --prod`, file://): each expression is compiled as a
// page script with NO module loader, so a page-side `import('/src/...')` fails here exactly as it does
// there. The assertions are on what the page reports and what the app's stores do, never on source text.
import { Script } from 'node:vm'

import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

import { readActiveTerminal, registerTerminalReader, setActiveTerminalId } from '@/app/right-sidebar/terminal/buffer'
import { createClientSessionState } from '@/lib/chat-runtime'
import { reconnectGateway } from '@/store/gateway-reconnect'
import { setInterfaceMode } from '@/store/interface-mode'
import { $reviewOpen, closeReview } from '@/store/review'
import { $activeSessionId, $currentCwd, $messages, $sessionsLoading, setBusy } from '@/store/session'
import { $sessionStates } from '@/store/session-states'

// Typed by the sibling .d.mts declarations (the convention for .mjs modules a TypeScript file imports).
import { requireDriver, SELECTORS } from '../../../scripts/perf/lib/cdp.mjs'
import { readinessProbe } from '../../../scripts/perf/lib/composer-ready.mjs'
import { waitIdle } from '../../../scripts/perf/lib/idle.mjs'
import { BUSY_WORKSPACE_DRIVE, reopenReview, SAMPLE_TERMINALS } from '../../../scripts/perf/scenarios/busy-workspace.mjs'
import { FIRST_PROGRESS_DRIVE, recorder } from '../../../scripts/perf/scenarios/first-progress.mjs'

vi.mock('@/store/gateway-reconnect', () => ({ reconnectGateway: vi.fn(async () => undefined) }))

type Drive = Record<string, unknown>
declare global {
  interface Window {
    __BUSY__?: unknown
    __FIRST_PROGRESS__?: { attributed: () => Record<string, unknown>[]; finalSegment: () => null | string; frames: Record<string, unknown>[]; stop: () => void }
    __PERF_OWNERS__?: { tags: Record<string, { submissions?: string[]; submits: number; sessions: string[] }> }
  }
}

/** A CDP Runtime.evaluate stand-in: a page script (awaited, returned by value), no module loader. */
const page = {
  sent: [] as unknown[],
  async eval(expression: string) {
    const value = await new Script(expression, { filename: 'page-expression.js' }).runInThisContext()

    return value === undefined ? undefined : JSON.parse(JSON.stringify(value))
  },
  async send(...args: unknown[]) {
    page.sent.push(args)
  }
}

const frame = () => new Promise(resolve => requestAnimationFrame(resolve))
let probe: Drive

beforeAll(async () => {
  await import('./perf-probe')
  probe = window.__PERF_DRIVE__ as unknown as Drive
})

afterEach(() => {
  ;(window as unknown as { __PERF_DRIVE__?: Drive }).__PERF_DRIVE__ = probe
  window.__FIRST_PROGRESS__?.stop()
  delete window.__FIRST_PROGRESS__
  delete window.__BUSY__
  delete window.__PERF_OWNERS__
  $activeSessionId.set(null)
  $sessionStates.set({})
  $messages.set([])
  $sessionsLoading.set(false)
  setBusy(false)
  closeReview()
  globalThis.document.body.innerHTML = ''
})

const withDrive = (drive: Drive | undefined) => {
  ;(window as unknown as { __PERF_DRIVE__?: Drive }).__PERF_DRIVE__ = drive
}

describe('perf scenario page code against the bundled probe, with no module loader (production renderer)', () => {
  it('a page-side source import cannot load here, as in a file:// renderer', async () => {
    await expect(page.eval("import('/src/store/session.ts')")).rejects.toThrow()
  })

  it.each([
    ['first-progress', FIRST_PROGRESS_DRIVE],
    ['busy-workspace', BUSY_WORKSPACE_DRIVE]
  ])('the probe offers every method %s requires', async (_, methods) => {
    await expect(requireDriver(page, methods)).resolves.toBeUndefined()
  })

  it('a page without the probe, or with a method missing, is refused and the missing method named', async () => {
    withDrive(undefined)
    await expect(requireDriver(page, FIRST_PROGRESS_DRIVE)).rejects.toThrow(/__PERF_DRIVE__ not on window/)
    withDrive({ ...probe, readTerminals: undefined })
    await expect(requireDriver(page, BUSY_WORKSPACE_DRIVE)).rejects.toThrow(/__PERF_DRIVE__ lacks readTerminals\b/)
  })

  it('the idle read behind every cleanup follows the app: busy while a chat works, idle once none does', async () => {
    $sessionStates.set({ 'runtime-1': { ...createClientSessionState('stored-1'), busy: true } } as never)
    expect(await waitIdle(page, 300)).toBe(false)
    $sessionStates.set({})
    expect(await waitIdle(page, 300)).toBe(true)
  })

  it.each([
    ['no probe', undefined],
    ['workingSessions throws', { workingSessions: () => { throw new Error('boom') } }],
    ['workingSessions answers nothing', { workingSessions: () => undefined }]
  ])('an idle state the page cannot read is never idle (%s)', async (_, override) => {
    withDrive(override && { ...probe, ...override })
    expect(await waitIdle(page, 300)).toBe(false)
  })

  it('readiness reports whether the session list has settled, and unknown without the probe', async () => {
    globalThis.document.body.innerHTML = `<div data-slot="composer-rich-input" contenteditable="true"></div>`
    expect(globalThis.document.querySelector(SELECTORS.composer)).not.toBeNull()
    $sessionsLoading.set(true)
    expect((await page.eval(readinessProbe(SELECTORS.composer))).sessionsSettled).toBe(false)
    $sessionsLoading.set(false)
    expect((await page.eval(readinessProbe(SELECTORS.composer))).sessionsSettled).toBe(true)
    withDrive(undefined)
    expect(await page.eval(readinessProbe(SELECTORS.composer))).toMatchObject({ connected: false, sessionsSettled: null })
  })

  it('sessionBusy is the given session\'s own turn, not the foreground flag; activeSession is the chat in front', () => {
    setBusy(true)
    $sessionStates.set({ s1: { ...createClientSessionState('stored-1'), busy: false }, s2: { ...createClientSessionState('stored-2'), busy: true } } as never)
    $activeSessionId.set('s1')
    const d = probe as { activeSession: () => unknown; sessionBusy: (id: string) => boolean }
    expect([d.activeSession(), d.sessionBusy('s1'), d.sessionBusy('s2')]).toEqual(['s1', false, true])
  })

  describe('the first-progress recorder samples only the measured turn (Astra r5)', () => {
    const TAG = '[turn:fpr6-1]'
    const ANSWER = 'REPLAY-ANSWER the tool-first replay finished and the result is ready.'
    const innerText = Object.getOwnPropertyDescriptor(HTMLElement.prototype, 'innerText')
    // jsdom lays nothing out: a minimal layout for the recorder's visibility read (one decision for the evidence and
    // the answer). The transcript viewport spans y 0..800; the i-th tool row or reply text part (document order) sits
    // at y 300 + 30i, or 1500 px lower while `layout.away` (the reader scrolled up, the work kept mounted below); the
    // hit test returns the element at that line.
    const layout = { away: false }
    const box = (top: number, height: number) => ({ top, bottom: top + height, left: 0, right: 600, width: 600, height, x: 0, y: top, toJSON: () => ({}) })
    const LAID = '[data-reply-content], [data-slot="tool-block"]'
    const parts = () => [...globalThis.document.querySelectorAll(LAID)]
    const partTop = (el: Element) => 300 + 30 * parts().indexOf(el) + (layout.away ? 1500 : 0)
    const saved = { rect: Element.prototype.getBoundingClientRect, rangeRects: Range.prototype.getClientRects, hit: globalThis.document.elementFromPoint }
    beforeAll(() => {
      // jsdom paints nothing, so innerText is its text content here
      Object.defineProperty(HTMLElement.prototype, 'innerText', { configurable: true, get() { return this.textContent } })
      Element.prototype.getBoundingClientRect = function () {
        return (this.matches('[data-slot="aui_thread-viewport"]') ? box(0, 800) : box(0, 0)) as DOMRect
      }
      Range.prototype.getClientRects = function () {
        const part = (this.startContainer.parentElement as Element | null)?.closest(LAID)
        return (part ? [box(partTop(part), 20)] : []) as unknown as DOMRectList
      }
      globalThis.document.elementFromPoint = (_x: number, y: number) => parts().find(p => y >= partTop(p) && y <= partTop(p) + 20) ?? null
    })
    afterAll(() => {
      if (innerText) {
        Object.defineProperty(HTMLElement.prototype, 'innerText', innerText)
      } else {
        delete (HTMLElement.prototype as { innerText?: string }).innerText
      }
      Element.prototype.getBoundingClientRect = saved.rect
      Range.prototype.getClientRects = saved.rangeRects
      globalThis.document.elementFromPoint = saved.hit
    })
    afterEach(() => { layout.away = false })

    // One chat's thread as the app renders it: per turn, the user's message then the assistant's messages
    // (data-message-id) and their parts; the store holds the same messages as `$messages`.
    const asst = (id: string, parts: string) => `<div data-slot="aui_assistant-message-root" data-role="assistant" data-message-id="${id}">${parts}</div>`
    const pairHtml = (tag: string, ...messages: string[]) =>
      `<div data-slot="aui_turn-pair"><div data-slot="aui_user-message-root" data-role="user">${tag} time a tool-first turn [replay:tool-first]</div>` +
      `${messages.join('')}</div>`
    const TOOL = '<div data-slot="tool-block">terminal sleep 2</div>'
    const reply = (text: string) => `<div data-reply-content="">${text}</div>`
    const REPLY = reply(ANSWER)
    const show = (...pairs: string[]) => {
      globalThis.document.body.innerHTML = `<div data-slot="aui_thread-viewport"><div data-slot="aui_thread-content">${pairs.join('')}</div></div>`
    }
    const busy = (states: Record<string, boolean>) =>
      $sessionStates.set(Object.fromEntries(Object.entries(states).map(([id, b]) => [id, { ...createClientSessionState(`stored-${id}`), busy: b }])) as never)
    const submitted = (submits = 1, sessions = ['s1']) => { window.__PERF_OWNERS__ = { tags: { [TAG]: { submits, sessions, submissions: ['sub1'] } } } }
    const text = (t: string) => ({ type: 'text', text: t })
    const call = { type: 'tool-call', toolCallId: 'c1', toolName: 'terminal', args: {}, argsText: '{}' }
    // the store: the measured send's user message, then assistant messages with these parts
    const stored = (...assistants: [string, object[]][]) =>
      $messages.set([{ id: 'user-sub1', role: 'user', parts: [text(`${TAG} time a tool-first turn`)] },
        ...assistants.map(([id, parts]) => ({ id, role: 'assistant', parts }))] as never)
    const KEYS = ['bound', 'ambiguous', 'front', 'shown', 'evidence', 'answer', 'working'] as const
    // the frames as the scenario reads them: attributed once more is known (a note is never final)
    const frames = () => window.__FIRST_PROGRESS__!.attributed().map(f => Object.fromEntries(KEYS.map(k => [k, f[k]])))
    const last = () => frames().at(-1)
    const finalSegment = () => window.__FIRST_PROGRESS__!.finalSegment()
    const settle = async () => { await frame(); await frame() }
    const start = (answer = ANSWER, evidence = ['sleep 2', 'REPLAY-ANSWER']) => page.eval(recorder(TAG, { evidence, answer }))

    it('is unbound before its own prompt.submit, then reads its pair: echo, tool row, reply, idle', async () => {
      await start()
      expect(last()).toMatchObject({ bound: false, shown: false, working: true })
      // a new chat: the echo paints before the session exists; it acknowledges, nothing else counts yet
      stored(['a1', [call, text(ANSWER)]])
      show(pairHtml(TAG, asst('a1', TOOL + REPLY)))
      await settle()
      expect(last()).toEqual({ bound: false, ambiguous: false, front: true, shown: true, evidence: false, answer: [], working: true })
      $activeSessionId.set('s1')
      submitted()
      busy({ s1: true })
      stored(['a1', []])
      show(pairHtml(TAG, asst('a1', '')))
      await settle()
      expect(last()).toEqual({ bound: true, ambiguous: false, front: true, shown: true, evidence: false, answer: [], working: true })
      stored(['a1', [call]])
      show(pairHtml(TAG, asst('a1', TOOL)))
      await settle()
      expect(last()).toMatchObject({ evidence: true, answer: [] })
      stored(['a1', [call, text(ANSWER)]])
      show(pairHtml(TAG, asst('a1', TOOL + REPLY)))
      await settle()
      // shown, but which segment is final is not decided while the turn works
      expect([last()?.answer, last()?.working, finalSegment()]).toEqual([['1.0'], true, null])
      busy({ s1: false })
      await settle()
      expect([last()?.answer, last()?.working, finalSegment()]).toEqual([['1.0'], false, '1.0'])
    })

    it('a note before a tool call holding the answer is never the final segment, whatever its text (p26)', async () => {
      $activeSessionId.set('s1')
      submitted()
      busy({ s1: true })
      await start()
      // live: the note's bubble (note, its tool call), then the final text's bubble with the same text
      stored(['a1', [text(ANSWER), call]])
      show(pairHtml(TAG, asst('a1', REPLY + TOOL)))
      await settle()
      expect(last()?.answer).toEqual(['0.0'])
      stored(['a1', [text(ANSWER), call]], ['a2', [text(ANSWER)]])
      show(pairHtml(TAG, asst('a1', REPLY + TOOL), asst('a2', REPLY)))
      await settle()
      expect(last()?.answer).toEqual(['0.0', '1.0'])
      // settled: the stored merged message (a new id) replaces both; the note folds away
      busy({ s1: false })
      stored(['row-9', [text(ANSWER), call, text(ANSWER)]])
      show(pairHtml(TAG, asst('row-9', TOOL + REPLY)))
      await settle()
      expect([last()?.answer, finalSegment()]).toEqual([['1.0'], '1.0'])
      // note-only: the final text does not hold the answer, so the settled final segment is never shown with it
      stored(['row-9', [text(ANSWER), call, text('All done here.')]])
      show(pairHtml(TAG, asst('row-9', TOOL + reply('All done here.'))))
      await settle()
      expect([last()?.answer, finalSegment()]).toEqual([[], '1.0'])
    })

    it('a tool row holding the configured answer text is evidence, never the answer; a real reply with it is', async () => {
      $activeSessionId.set('s1')
      submitted()
      busy({ s1: false })
      stored(['a1', [call, text(ANSWER)]])
      await start('sleep 2')
      show(pairHtml(TAG, asst('a1', TOOL + REPLY)))
      await settle()
      expect(last()).toMatchObject({ evidence: true, answer: [], working: false })
      stored(['a1', [call, text('Ran sleep 2; done.')]])
      show(pairHtml(TAG, asst('a1', TOOL + reply('Ran sleep 2; done.'))))
      await settle()
      expect([last()?.answer, finalSegment()]).toEqual([['1.0'], '1.0'])
    })

    it('another chat in front with the same completed turn, idle, is never this turn; switching back reads it again', async () => {
      submitted()
      busy({ s1: true, f1: false })
      setBusy(false) // the foreground chat is idle
      $activeSessionId.set('f1')
      stored(['a1', [call, text(ANSWER)]])
      show(pairHtml('[turn:fpold-1]', asst('a1', TOOL + REPLY)))
      await start()
      await settle()
      expect(last()).toEqual({ bound: true, ambiguous: false, front: false, shown: false, evidence: false, answer: [], working: true })
      busy({ s1: false, f1: false }) // the measured chat finished while away: still nothing seen of it
      await settle()
      expect([last()?.front, last()?.answer, finalSegment()]).toEqual([false, [], null])
      show(pairHtml(TAG, asst('a1', TOOL + REPLY)))
      $activeSessionId.set('s1')
      await settle()
      expect([last()?.front, last()?.answer, finalSegment()]).toEqual([true, ['1.0'], '1.0'])
    })

    it('credits the final text\'s first paint even when the store holds it only a sample later', async () => {
      $activeSessionId.set('s1')
      submitted()
      busy({ s1: true })
      await start()
      stored(['a1', [text(ANSWER), call]])
      show(pairHtml(TAG, asst('a1', REPLY + TOOL)))
      await settle()
      // the final bubble paints its text before the store has its text part
      stored(['a1', [text(ANSWER), call]], ['a2', []])
      show(pairHtml(TAG, asst('a1', REPLY + TOOL), asst('a2', REPLY)))
      await settle()
      const painted = window.__FIRST_PROGRESS__!.frames.at(-1)!.at
      stored(['a1', [text(ANSWER), call]], ['a2', [text(ANSWER)]])
      busy({ s1: false })
      await settle()
      const final = window.__FIRST_PROGRESS__!.attributed().find(f => f.final)
      expect([final?.at, finalSegment()]).toEqual([painted, '1.0'])
    })

    it('an answer painted while the reader is scrolled away is credited when a scroll brings it into view, with no DOM change (Astra R6)', async () => {
      $activeSessionId.set('s1')
      submitted()
      busy({ s1: true })
      await start()
      layout.away = true
      stored(['a1', [call, text(ANSWER)]])
      show(pairHtml(TAG, asst('a1', TOOL + REPLY)))
      await settle()
      busy({ s1: false })
      await settle()
      expect(window.__FIRST_PROGRESS__!.attributed().some(f => f.final)).toBe(false)
      expect(window.__FIRST_PROGRESS__!.attributed().at(-1)).toMatchObject({ painted: true, final: false, working: false })
      // the tool row and the answer are mounted, not seen: no evidence either (Astra R7 #1), and nothing unverifiable
      expect(window.__FIRST_PROGRESS__!.attributed().some(f => f.evidence || f.evidenceUnverified)).toBe(false)
      expect(window.__FIRST_PROGRESS__!.attributed().at(-1)).toMatchObject({ evidenceMounted: true })
      // the reader scrolls back: only a scroll event, the DOM is untouched
      const n = window.__FIRST_PROGRESS__!.frames.length
      layout.away = false
      globalThis.document.querySelector('[data-slot="aui_thread-viewport"]')!.dispatchEvent(new Event('scroll'))
      await settle()
      const all = window.__FIRST_PROGRESS__!.attributed()
      expect(all.length).toBe(n + 1)
      expect(all.at(-1)).toMatchObject({ painted: true, final: true, evidence: true })
      expect(all.filter(f => f.final)).toHaveLength(1)
      expect(all.findIndex(f => f.evidence)).toBe(all.length - 1)
      // and after stop() a scroll adds nothing
      window.__FIRST_PROGRESS__!.stop()
      layout.away = true
      globalThis.document.querySelector('[data-slot="aui_thread-viewport"]')!.dispatchEvent(new Event('scroll'))
      await settle()
      expect(window.__FIRST_PROGRESS__!.frames.length).toBe(n + 1)
    })

    it('a successor turn in the store is not part of the measured turn: its final text is not the final segment', async () => {
      $activeSessionId.set('s1')
      submitted()
      busy({ s1: false })
      await start()
      $messages.set([{ id: 'user-sub1', role: 'user', parts: [text(`${TAG} time a tool-first turn`)] },
        { id: 'a1', role: 'assistant', parts: [call, text(ANSWER)] },
        { id: 'user-sub2', role: 'user', parts: [text('[turn:fpr6-2] next')] },
        { id: 'a2', role: 'assistant', parts: [call, call, text('later')] }] as never)
      show(pairHtml(TAG, asst('a1', TOOL + REPLY)), pairHtml('[turn:fpr6-2]', asst('a2', TOOL + reply('later'))))
      await settle()
      expect([last()?.answer, finalSegment()]).toEqual([['1.0'], '1.0'])
    })

    it('a newer pair in the measured chat (a successor) is not read in place of the measured one', async () => {
      $activeSessionId.set('s1')
      submitted()
      busy({ s1: true })
      stored(['a1', [call]])
      await start()
      show(pairHtml(TAG, asst('a1', TOOL)), pairHtml('[turn:fpr6-2]', asst('a2', TOOL + REPLY)))
      await settle()
      expect(last()).toMatchObject({ front: true, evidence: true, answer: [], working: true })
    })

    it('an ambiguous identity (submitted twice, into two chats, or two pairs) is flagged and never read', async () => {
      $activeSessionId.set('s1')
      busy({ s1: false })
      stored(['a1', [call, text(ANSWER)]])
      show(pairHtml(TAG, asst('a1', TOOL + REPLY)))
      submitted(2)
      await start()
      expect([last()?.ambiguous, last()?.front, last()?.answer, finalSegment()]).toEqual([true, false, [], null])
      submitted(1, ['s1', 's2'])
      busy({ s1: true })
      await settle()
      expect([last()?.ambiguous, last()?.answer]).toEqual([true, []])
      submitted()
      show(pairHtml(TAG, asst('a1', TOOL + REPLY)), pairHtml(TAG, asst('a1', TOOL + REPLY)))
      await settle()
      expect([last()?.ambiguous, last()?.answer, finalSegment()]).toEqual([true, [], null])
    })

    it('stops on stop(): a sample already queued, a later paint or a session change adds nothing', async () => {
      $activeSessionId.set('s1')
      submitted()
      busy({ s1: true })
      stored(['a1', [call]])
      show(pairHtml(TAG, asst('a1', TOOL)))
      await start()
      await settle()
      const before = frames().length
      stored(['a1', [call, text(ANSWER)]])
      show(pairHtml(TAG, asst('a1', TOOL + REPLY))) // queues a sample for the next frame
      await Promise.resolve()
      window.__FIRST_PROGRESS__!.stop()
      await settle()
      busy({ s1: false })
      $activeSessionId.set('f1')
      await settle()
      expect(frames().length).toBe(before)
    })
  })

  it('the terminal sampler counts each agent terminal\'s writes through the probe and leaves the last one selected', async () => {
    const text = (n: number) => Array.from({ length: n }, (_, i) => `background result ${i + 1} ${'x'.repeat(60)}`).join('\n')
    const off = [registerTerminalReader('t1', () => ({ text: text(3) }) as never), registerTerminalReader('t2', () => ({ text: text(1) }) as never)]
    setActiveTerminalId('t0')
    window.__BUSY__ = { pane: { terminalIds: ['t0', 't1', 't2', 't3'] }, bgWrites: 3 }

    try {
      expect(await page.eval(SAMPLE_TERMINALS)).toEqual({ written: 3, lines: [3, 1, -1], seen: [3, 1, -1] })
      expect(readActiveTerminal()).toBeNull() // t3, the last terminal, is selected again (it has no reader)
    } finally {
      off.forEach(f => f())
    }
  })

  it('readTerminals reads each terminal it is given and then selects the terminal it was asked to', async () => {
    const off = [registerTerminalReader('t1', () => ({ text: 'one' }) as never), registerTerminalReader('t2', () => ({ text: 'two' }) as never)]

    try {
      expect((probe.readTerminals as (ids: string[], o: object, after: null | string) => unknown)(['t1', 't2', 't9'], {}, 't1')).toEqual(['one', 'two', null])
      expect(readActiveTerminal()).toEqual({ text: 'one' })
    } finally {
      off.forEach(f => f())
    }
  })

  it('a terminal read that misbehaves fails the sample instead of counting it delivered', async () => {
    window.__BUSY__ = { pane: { terminalIds: ['t0', 't1'] }, bgWrites: 3 }
    withDrive({ ...probe, readTerminals: () => { throw new Error('terminal gone') } })
    await expect(page.eval(SAMPLE_TERMINALS)).rejects.toThrow('terminal gone')
  })

  it('the review reopen points the chat at the repo and reopens Review through the app stores', async () => {
    setInterfaceMode('advanced') // Review is a pane of the advanced layout (the perf rig seeds it)
    // stands in for the Review pane: rendered while the app's $reviewOpen is set (jsdom has no innerText)
    const pane = $reviewOpen.subscribe(open => {
      globalThis.document.body.innerHTML = open ? `<div data-slot="review-pane">pending-change.ts</div>` : ''
      const el = globalThis.document.querySelector('[data-slot="review-pane"]')
      el && Object.defineProperty(el, 'innerText', { get: () => el.textContent })
    })

    try {
      const result = await reopenReview(page, '/repo/review', 'pending-change.ts')
      expect(result.ms).toBeGreaterThanOrEqual(0)
      expect([$currentCwd.get(), $reviewOpen.get()]).toEqual(['/repo/review', true])
    } finally {
      pane()
    }
  })

  it('the redial asks the app to re-dial with revalidation', async () => {
    await page.eval('window.__PERF_DRIVE__.reconnect({ forceRevalidate: true })')
    expect(vi.mocked(reconnectGateway)).toHaveBeenCalledWith({ forceRevalidate: true })
  })
})
