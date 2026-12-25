// @vitest-environment jsdom
// The timing scenarios' page code (scripts/perf) executed against this probe, the way the harness runs it
// through CDP in a production perf renderer (`--spawn --prod`, file://): each expression is compiled as a
// page script with NO module loader, so a page-side `import('/src/...')` fails here exactly as it does
// there. The assertions are on what the page reports and what the app's stores do, never on source text.
import { Script } from 'node:vm'

import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

import { readActiveTerminal, registerTerminalReader, setActiveTerminalId } from '@/app/right-sidebar/terminal/buffer'
import { createClientSessionState } from '@/lib/chat-runtime'
import { reconnectGateway } from '@/store/gateway-reconnect'
import { setInterfaceMode } from '@/store/interface-mode'
import { $reviewOpen, closeReview } from '@/store/review'
import { $currentCwd, $sessionsLoading, setBusy } from '@/store/session'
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
    __FIRST_PROGRESS__?: { frames: { working: boolean }[]; stop: () => void }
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

  it('the first-progress recorder samples the chat working and idle as the app flips busy, and stops listening', async () => {
    await page.eval(recorder(0, { evidence: ['evidence'], answer: 'answer' }))
    const frames = () => window.__FIRST_PROGRESS__!.frames.map(f => f.working)
    setBusy(true)
    await frame()
    await frame()
    setBusy(false)
    await frame()
    await frame()
    expect(frames()).toEqual([false, true, false])
    window.__FIRST_PROGRESS__!.stop()
    setBusy(true)
    await frame()
    await frame()
    expect(frames()).toEqual([false, true, false])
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
