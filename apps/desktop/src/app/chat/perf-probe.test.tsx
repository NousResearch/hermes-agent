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
import { $activeSessionId, $currentCwd, $sessionsLoading, setBusy } from '@/store/session'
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
    __FIRST_PROGRESS__?: { frames: Record<string, unknown>[]; stop: () => void }
    __PERF_OWNERS__?: { tags: Record<string, { submits: number; sessions: string[] }> }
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
    beforeAll(() => {
      // jsdom paints nothing, so innerText is its text content here
      Object.defineProperty(HTMLElement.prototype, 'innerText', { configurable: true, get() { return this.textContent } })
    })
    afterAll(() => {
      if (innerText) {
        Object.defineProperty(HTMLElement.prototype, 'innerText', innerText)
      } else {
        delete (HTMLElement.prototype as { innerText?: string }).innerText
      }
    })

    // One chat's thread as the app renders it: per turn, the user's message then the assistant's parts.
    const pairHtml = (tag: string, parts: string) =>
      `<div data-slot="aui_turn-pair"><div data-slot="aui_user-message-root" data-role="user">${tag} time a tool-first turn [replay:tool-first]</div>` +
      `<div data-slot="aui_assistant-message-root" data-role="assistant">${parts}</div></div>`
    const TOOL = '<div data-slot="tool-block">terminal sleep 2</div>'
    const REPLY = `<div data-reply-content="">${ANSWER}</div>`
    const show = (...pairs: string[]) => { globalThis.document.body.innerHTML = `<div data-slot="aui_thread-content">${pairs.join('')}</div>` }
    const busy = (states: Record<string, boolean>) =>
      $sessionStates.set(Object.fromEntries(Object.entries(states).map(([id, b]) => [id, { ...createClientSessionState(`stored-${id}`), busy: b }])) as never)
    const submitted = (submits = 1, sessions = ['s1']) => { window.__PERF_OWNERS__ = { tags: { [TAG]: { submits, sessions } } } }
    const KEYS = ['bound', 'ambiguous', 'front', 'shown', 'evidence', 'final', 'working'] as const
    const frames = () => window.__FIRST_PROGRESS__!.frames.map(f => Object.fromEntries(KEYS.map(k => [k, f[k]])))
    const last = () => frames().at(-1)
    const settle = async () => { await frame(); await frame() }
    const start = (answer = ANSWER, evidence = ['sleep 2', 'REPLAY-ANSWER']) => page.eval(recorder(TAG, { evidence, answer }))

    it('is unbound before its own prompt.submit, then reads its pair: echo, tool row, reply, idle', async () => {
      await start()
      expect(last()).toMatchObject({ bound: false, shown: false, working: true })
      // a new chat: the echo paints before the session exists; it acknowledges, nothing else counts yet
      show(pairHtml(TAG, TOOL + REPLY))
      await settle()
      expect(last()).toEqual({ bound: false, ambiguous: false, front: true, shown: true, evidence: false, final: false, working: true })
      $activeSessionId.set('s1')
      submitted()
      busy({ s1: true })
      show(pairHtml(TAG, ''))
      await settle()
      expect(last()).toEqual({ bound: true, ambiguous: false, front: true, shown: true, evidence: false, final: false, working: true })
      show(pairHtml(TAG, TOOL))
      await settle()
      expect(last()).toMatchObject({ evidence: true, final: false })
      show(pairHtml(TAG, TOOL + REPLY))
      await settle()
      expect(last()).toMatchObject({ final: true, working: true })
      busy({ s1: false })
      await settle()
      expect(last()).toMatchObject({ final: true, working: false })
    })

    it('a tool row holding the configured answer text is evidence, never the answer; a real reply with it is', async () => {
      $activeSessionId.set('s1')
      submitted()
      busy({ s1: false })
      await start('sleep 2')
      show(pairHtml(TAG, TOOL + REPLY))
      await settle()
      expect(last()).toMatchObject({ evidence: true, final: false, working: false })
      show(pairHtml(TAG, TOOL + '<div data-reply-content="">Ran sleep 2; done.</div>'))
      await settle()
      expect(last()).toMatchObject({ final: true })
    })

    it('another chat in front with the same completed turn, idle, is never this turn; switching back reads it again', async () => {
      submitted()
      busy({ s1: true, f1: false })
      setBusy(false) // the foreground chat is idle
      $activeSessionId.set('f1')
      show(pairHtml('[turn:fpold-1]', TOOL + REPLY))
      await start()
      await settle()
      expect(last()).toEqual({ bound: true, ambiguous: false, front: false, shown: false, evidence: false, final: false, working: true })
      busy({ s1: false, f1: false }) // the measured chat finished while away: still nothing seen of it
      await settle()
      expect(last()).toMatchObject({ front: false, final: false, working: false })
      show(pairHtml(TAG, TOOL + REPLY))
      $activeSessionId.set('s1')
      await settle()
      expect(last()).toMatchObject({ front: true, final: true, working: false })
    })

    it('a newer pair in the measured chat (a successor) is not read in place of the measured one', async () => {
      $activeSessionId.set('s1')
      submitted()
      busy({ s1: true })
      await start()
      show(pairHtml(TAG, TOOL), pairHtml('[turn:fpr6-2]', TOOL + REPLY))
      await settle()
      expect(last()).toMatchObject({ front: true, evidence: true, final: false, working: true })
    })

    it('an ambiguous identity (submitted twice, into two chats, or two pairs) is flagged and never read', async () => {
      $activeSessionId.set('s1')
      busy({ s1: false })
      show(pairHtml(TAG, TOOL + REPLY))
      submitted(2)
      await start()
      expect(last()).toMatchObject({ bound: true, ambiguous: true, front: false, final: false })
      submitted(1, ['s1', 's2'])
      busy({ s1: true })
      await settle()
      expect(last()).toMatchObject({ ambiguous: true, final: false })
      submitted()
      show(pairHtml(TAG, TOOL + REPLY), pairHtml(TAG, TOOL + REPLY))
      await settle()
      expect(last()).toMatchObject({ ambiguous: true, final: false })
    })

    it('stops on stop(): a sample already queued, a later paint or a session change adds nothing', async () => {
      $activeSessionId.set('s1')
      submitted()
      busy({ s1: true })
      show(pairHtml(TAG, TOOL))
      await start()
      await settle()
      const before = frames().length
      show(pairHtml(TAG, TOOL + REPLY)) // queues a sample for the next frame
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
