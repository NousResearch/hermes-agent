import { EventEmitter } from 'node:events'
import { createContext, runInContext } from 'node:vm'

import { afterEach, beforeEach, expect, test, vi } from 'vitest'

import { createFirstPaintRecovery, type FrameProbe } from './first-paint-recovery'
import { installWindowRendererLifecycle } from './window-renderer-lifecycle'

interface Page {
  /** How long the page takes to answer a probe. */
  answerMs: number
  drew: boolean
  visible: boolean
}

const STUCK: Page = { answerMs: 800, drew: false, visible: true }
const HEALTHY: Page = { answerMs: 800, drew: true, visible: true }

class FakeContents extends EventEmitter {
  constructor(
    private page: Page,
    private readonly nextPage: Page
  ) {
    super()
  }

  executeJavaScript(_code: string): Promise<FrameProbe> {
    const { answerMs, drew, visible } = this.page

    return new Promise(resolve => setTimeout(() => resolve({ drew, visible }), answerMs))
  }

  forcefullyCrashRenderer = vi.fn(() => this.emit('render-process-gone', {}, { exitCode: 2, reason: 'crashed' }))

  reload = vi.fn(() => {
    this.page = this.nextPage
    this.emit('did-finish-load')
  })

  setPage(page: Page) {
    this.page = page
  }
}

/** The main window's wiring: the real lifecycle reloads, and only losses that are not ours are reported. */
function launch(first: Page, afterRestart: Page = HEALTHY) {
  const state = { destroyed: false, minimized: false, shown: true, teardown: false }
  const isIntentionalTeardown = () => state.teardown
  const log = vi.fn()
  const reportCrash = vi.fn()
  const showRecoveryPage = vi.fn()
  const recovery = createFirstPaintRecovery({ isIntentionalTeardown, log })
  const recentReloadTimesRef = { current: [] }

  const open = (page: Page, next: Page) => {
    const contents = new FakeContents(page, next)

    const win = {
      isDestroyed: () => state.destroyed,
      isMinimized: () => state.minimized,
      isVisible: () => state.shown,
      webContents: contents
    }

    recovery.watch(win)
    installWindowRendererLifecycle(win, {
      callbacks: { log: () => undefined, onRendererTerminated: showRecoveryPage, reload: contents.reload },
      isIntentionalTeardown,
      kind: 'main',
      onRendererGone: reason => {
        if (!recovery.takeOwnRestart()) {
          reportCrash(reason)
        }
      },
      recentReloadTimesRef
    })
    contents.emit('did-finish-load')

    return contents
  }

  return { contents: open(first, afterRestart), log, open, reportCrash, showRecoveryPage, state }
}

beforeEach(() => vi.useFakeTimers())
afterEach(() => vi.useRealTimers())

test('a page that answers but never draws gets a new process, and the user is not told of a crash', async () => {
  const { contents, log, reportCrash, showRecoveryPage } = launch(STUCK)

  await vi.advanceTimersByTimeAsync(10_000)

  expect(contents.forcefullyCrashRenderer).toHaveBeenCalledTimes(1)
  expect(contents.reload).toHaveBeenCalledTimes(1)
  expect(log).toHaveBeenLastCalledWith('[first-paint] the window draws after the restart')
  expect(reportCrash).not.toHaveBeenCalled()
  expect(showRecoveryPage).not.toHaveBeenCalled()
})

test('a real crash after the restart is still reported', async () => {
  const { contents, reportCrash } = launch(STUCK)

  await vi.advanceTimersByTimeAsync(10_000)
  contents.emit('render-process-gone', {}, { exitCode: 5, reason: 'crashed' })

  expect(reportCrash).toHaveBeenCalledExactlyOnceWith('crashed')
})

test('a first frame that lands between two probes counts', async () => {
  const requestAnimationFrame = vi.fn((callback: () => void) => (drawFrame = callback))
  let drawFrame = () => {}

  const page = createContext({
    document: { visibilityState: 'visible' },
    requestAnimationFrame,
    setTimeout
  })

  const { contents } = launch(STUCK)
  contents.executeJavaScript = code => runInContext(code, page) as Promise<FrameProbe>

  // The fourth probe has given up and the fifth has not asked yet. No second frame follows.
  await vi.advanceTimersByTimeAsync(5_000)
  drawFrame()
  await vi.advanceTimersByTimeAsync(10_000)

  expect(contents.forcefullyCrashRenderer).not.toHaveBeenCalled()
  expect(requestAnimationFrame).toHaveBeenCalledTimes(1)
})

test('a window that draws is left alone', async () => {
  const { contents, log } = launch(HEALTHY)

  await vi.advanceTimersByTimeAsync(60_000)

  expect(contents.forcefullyCrashRenderer).not.toHaveBeenCalled()
  expect(log).not.toHaveBeenCalled()
})

test('a slow machine that has not drawn yet is given its time', async () => {
  const { contents } = launch({ ...STUCK, answerMs: 3_000 })

  await vi.advanceTimersByTimeAsync(60_000)
  contents.setPage(HEALTHY)
  await vi.advanceTimersByTimeAsync(10_000)

  expect(contents.forcefullyCrashRenderer).not.toHaveBeenCalled()
})

test.each([
  ['minimized', { minimized: true }, STUCK],
  ['not shown yet', { shown: false }, STUCK],
  ['covered by another window', {}, { ...STUCK, visible: false }]
])('a window that is %s gets no frames by design and is left alone', async (_name, over, page) => {
  const { contents, state } = launch(page)
  Object.assign(state, over)

  await vi.advanceTimersByTimeAsync(60_000)

  expect(contents.forcefullyCrashRenderer).not.toHaveBeenCalled()
})

test('a restart that does not help is not repeated, not even for a reopened window', async () => {
  const { contents, log, open } = launch(STUCK, STUCK)

  await vi.advanceTimersByTimeAsync(120_000)
  expect(log).toHaveBeenLastCalledWith('[first-paint] the window still draws nothing after the restart')
  log.mockClear()
  const reopened = open(STUCK, STUCK)
  await vi.advanceTimersByTimeAsync(120_000)

  expect(contents.forcefullyCrashRenderer).toHaveBeenCalledTimes(1)
  expect(reopened.forcefullyCrashRenderer).not.toHaveBeenCalled()
  expect(log).not.toHaveBeenCalled()
})

test('a late fifth reply cannot restart a replacement page', async () => {
  const { contents } = launch(STUCK)

  // The fifth probe has started but its reply still belongs to the old page.
  await vi.advanceTimersByTimeAsync(5_500)
  contents.setPage(HEALTHY)
  contents.emit('did-finish-load')
  await vi.advanceTimersByTimeAsync(10_000)

  expect(contents.forcefullyCrashRenderer).not.toHaveBeenCalled()
})

test.each(['destroyed', 'teardown'] as const)('nothing restarts once the window is in %s', async key => {
  const { contents, state } = launch(STUCK)

  await vi.advanceTimersByTimeAsync(3_000)
  state[key] = true
  await vi.advanceTimersByTimeAsync(60_000)

  expect(contents.forcefullyCrashRenderer).not.toHaveBeenCalled()
})
