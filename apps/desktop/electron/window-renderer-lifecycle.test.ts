import assert from 'node:assert/strict'

import { test } from 'vitest'

import {
  createRendererRecovery,
  installWindowRendererLifecycle,
  peerRendererCallbacks,
  pruneReloadTimes,
  shouldReloadAfterFailedLoad,
  shouldReloadAfterRendererGone
} from './window-renderer-lifecycle'

// Fake Electron surface — real listener wiring, no Electron import. Mirrors
// how the rest of electron/*.test.ts exercises Electron-free modules.
function makeFakeWindow(overrides: { destroyed?: boolean } = {}) {
  const listeners = new Map<string, ((...args: any[]) => void)[]>()
  const reloadCalls: number[] = []
  let destroyed = overrides.destroyed ?? false

  const win = {
    isDestroyed: () => destroyed,
    setDestroyed: (value: boolean) => {
      destroyed = value
    },
    webContents: {
      on: (event: string, listener: (...args: any[]) => void) => {
        const list = listeners.get(event) ?? []

        list.push(listener)
        listeners.set(event, list)
      },
      removeListener: (event: string, listener: (...args: any[]) => void) => {
        const list = listeners.get(event) ?? []

        listeners.set(
          event,
          list.filter(candidate => candidate !== listener)
        )
      },
      emit: (event: string, ...args: unknown[]) => {
        for (const listener of listeners.get(event) ?? []) {
          listener(...args)
        }
      },
      reload: () => {
        reloadCalls.push(1)
      },
      listenerCount: (event: string) => (listeners.get(event) ?? []).length
    },
    reloadCalls
  }

  return win
}

function makeOptions(win: ReturnType<typeof makeFakeWindow>, kind = 'secondary', extra: Record<string, unknown> = {}) {
  const logs: string[] = []

  const options = {
    kind,
    callbacks: {
      log: (message: string) => {
        logs.push(message)
      },
      reload: () => {
        win.webContents.reload()
      }
    },
    ...extra
  }

  return { logs, options }
}

// The reload fires on setImmediate (never from inside the event handler), so
// tests flush the deferred queue before asserting.
function flushDeferred(): Promise<void> {
  return new Promise(resolve => setImmediate(resolve))
}

test('shouldReloadAfterRendererGone reloads crashed/oom/killed on a live window', () => {
  assert.deepEqual(shouldReloadAfterRendererGone({ reason: 'crashed', isDestroyed: false, recentReloadTimes: [] }), {
    reload: true
  })
  assert.deepEqual(shouldReloadAfterRendererGone({ reason: 'oom', isDestroyed: false, recentReloadTimes: [] }), {
    reload: true
  })
  assert.deepEqual(shouldReloadAfterRendererGone({ reason: 'killed', isDestroyed: false, recentReloadTimes: [] }), {
    reload: true
  })
})

test('shouldReloadAfterRendererGone never reloads expected teardown or unknown reasons', () => {
  // A window the user closed reports reason 'killed' — reloading would pop it
  // back up after close. isDestroyed gates that case before reason matching.
  assert.deepEqual(shouldReloadAfterRendererGone({ reason: 'killed', isDestroyed: true, recentReloadTimes: [] }), {
    reload: false,
    suppressedReason: 'expected-teardown'
  })
  assert.deepEqual(
    shouldReloadAfterRendererGone({ reason: 'launch-failed', isDestroyed: false, recentReloadTimes: [] }),
    {
      reload: false,
      suppressedReason: 'unrecoverable-reason'
    }
  )
  assert.deepEqual(
    shouldReloadAfterRendererGone({ reason: 'unknown-reason', isDestroyed: false, recentReloadTimes: [] }),
    {
      reload: false,
      suppressedReason: 'unrecoverable-reason'
    }
  )
  assert.deepEqual(shouldReloadAfterRendererGone({ reason: undefined, isDestroyed: false, recentReloadTimes: [] }), {
    reload: false,
    suppressedReason: 'unrecoverable-reason'
  })
})

test('shouldReloadAfterRendererGone suppresses past the shared crash-loop budget', () => {
  const recentReloadTimes = [100, 50, 10]

  assert.deepEqual(
    shouldReloadAfterRendererGone({
      reason: 'crashed',
      isDestroyed: false,
      recentReloadTimes,
      reloadWindowMs: 60_000,
      reloadMax: 3,
      now: () => 200
    }),
    { reload: false, suppressedReason: 'crash-loop' }
  )

  // An expired budget entry frees a reload slot.
  const stale = [100, 50, 10]

  assert.deepEqual(
    shouldReloadAfterRendererGone({
      reason: 'crashed',
      isDestroyed: false,
      recentReloadTimes: stale,
      reloadWindowMs: 60_000,
      reloadMax: 3,
      now: () => 100_000
    }),
    { reload: true }
  )
})

test('installWindowRendererLifecycle logs and reloads a crashed secondary window', async () => {
  const win = makeFakeWindow()

  const { logs, options } = makeOptions(win, 'secondary', {
    callbacks: {
      log: (message: string) => {
        logs.push(message)
      },
      reload: () => {
        win.webContents.reload()
      }
    }
  })

  installWindowRendererLifecycle(win, options)
  win.webContents.emit('render-process-gone', {}, { reason: 'crashed', exitCode: 3 })
  await flushDeferred()

  assert.equal(win.reloadCalls.length, 1)
  assert.match(logs[0], /\[renderer:secondary\] render-process-gone reason=crashed exitCode=3/)
})

test('installWindowRendererLifecycle logs expected teardown without reloading', () => {
  const win = makeFakeWindow()
  const { logs, options } = makeOptions(win, 'secondary')

  installWindowRendererLifecycle(win, options)
  win.setDestroyed(true)
  win.webContents.emit('render-process-gone', {}, { reason: 'killed', exitCode: 1 })

  assert.equal(win.reloadCalls.length, 0)
  assert.match(logs[0], /render-process-gone reason=killed exitCode=1 \(expected teardown\)/)
})

test('installWindowRendererLifecycle suppresses a peer crash loop after the budget', async () => {
  const win = makeFakeWindow()

  const { logs, options } = makeOptions(win, 'instance', {
    reloadWindowMs: 60_000,
    reloadMax: 3,
    now: () => 1000
  })

  installWindowRendererLifecycle(win, options)

  for (let index = 0; index < 3; index += 1) {
    win.webContents.emit('render-process-gone', {}, { reason: 'crashed', exitCode: 3 })
  }

  await flushDeferred()
  assert.equal(win.reloadCalls.length, 3)

  win.webContents.emit('render-process-gone', {}, { reason: 'crashed', exitCode: 3 })
  await flushDeferred()

  assert.equal(win.reloadCalls.length, 3)
  assert.match(logs[logs.length - 1], /suppressing reload: 3 crashes within 60000ms/)
})

test('windows share one crash-loop budget via recentReloadTimesRef', async () => {
  const shared = { current: [] as number[] }
  const main = makeFakeWindow()
  const secondary = makeFakeWindow()

  const { logs: mainLogs, options: mainOptions } = makeOptions(main, 'main', {
    reloadWindowMs: 60_000,
    reloadMax: 3,
    now: () => 1000,
    recentReloadTimesRef: shared
  })

  const { logs: secondaryLogs, options: secondaryOptions } = makeOptions(secondary, 'secondary', {
    reloadWindowMs: 60_000,
    reloadMax: 3,
    now: () => 1000,
    recentReloadTimesRef: shared
  })

  installWindowRendererLifecycle(main, mainOptions)
  installWindowRendererLifecycle(secondary, secondaryOptions)

  for (let index = 0; index < 2; index += 1) {
    main.webContents.emit('render-process-gone', {}, { reason: 'crashed', exitCode: 3 })
  }

  // The secondary window's crash spends the last budget slot.
  secondary.webContents.emit('render-process-gone', {}, { reason: 'crashed', exitCode: 3 })
  await flushDeferred()
  assert.equal(secondary.reloadCalls.length, 1)

  // A fourth crash anywhere is suppressed.
  main.webContents.emit('render-process-gone', {}, { reason: 'crashed', exitCode: 3 })
  await flushDeferred()
  assert.equal(main.reloadCalls.length, 2)
  assert.match(mainLogs[mainLogs.length - 1], /suppressing reload/)
  assert.equal(secondaryLogs.length, 1)
})

test('log-only mode never reloads', () => {
  const win = makeFakeWindow()
  const { logs, options } = makeOptions(win, 'overlay')

  installWindowRendererLifecycle(win, options)
  win.webContents.emit('render-process-gone', {}, { reason: 'crashed', exitCode: 3 })

  assert.equal(win.reloadCalls.length, 0)
  assert.match(logs[0], /\[renderer:overlay\] render-process-gone reason=crashed exitCode=3/)
})

test('unresponsive is logged, never reloaded', () => {
  const win = makeFakeWindow()
  const { logs, options } = makeOptions(win, 'secondary')

  installWindowRendererLifecycle(win, options)
  win.webContents.emit('unresponsive')

  assert.equal(win.reloadCalls.length, 0)
  assert.equal(logs.length, 1)
})

test('did-fail-load on the main frame is logged, not reloaded', () => {
  const win = makeFakeWindow()
  const { logs, options } = makeOptions(win, 'instance')

  installWindowRendererLifecycle(win, options)
  win.webContents.emit('did-fail-load', {}, -3, 'ERR_ABORTED', 'file:///index.html', true)

  assert.equal(win.reloadCalls.length, 0)
  assert.match(logs[0], /\[renderer:instance\] did-fail-load code=-3 url=file:\/\/\/index\.html/)

  // Sub-frame failures are noise; the primary window never logged them.
  win.webContents.emit('did-fail-load', {}, -3, 'ERR_ABORTED', 'https://example.com/asset.js', false)
  assert.equal(logs.length, 1)
})

test('console-message events are NOT handled here (renderer-log.ts is the single owner)', () => {
  const win = makeFakeWindow()
  const { logs, options } = makeOptions(win, 'secondary')

  installWindowRendererLifecycle(win, options)

  // OAuth/portal windows install this helper for process events; their pages
  // must not be able to spill console output (tokens/PII) into desktop.log.
  win.webContents.emit(
    'console-message',
    {},
    { level: 3, message: 'boom', sourceUrl: 'file:///app.js', lineNumber: 42 }
  )

  assert.equal(win.webContents.listenerCount('console-message'), 0)
  assert.equal(logs.length, 0)
})

test('a specialized recovery page is not replaced by generic termination handling', () => {
  const win = makeFakeWindow()
  const pages: string[] = []
  installWindowRendererLifecycle(win, {
    kind: 'main',
    reloadMax: 0,
    callbacks: {
      log: () => {},
      onCrashLoopSuppressed: () => {
        pages.push('repair')
        return true
      },
      onRendererTerminated: () => pages.push('generic')
    }
  })
  win.webContents.emit('render-process-gone', {}, { reason: 'crashed', exitCode: 0xc0000409 })
  assert.deepEqual(pages, ['repair'])
})

test.each(['secondary', 'browser', 'instance'])('%s recovers its route or releases a never-shown window', kind => {
  for (const visible of [true, false]) {
    const loads: string[] = []
    const win = Object.assign(makeFakeWindow(), {
      isVisible: () => visible,
      once: () => {},
      destroy: () => win.setDestroyed(true),
      loadURL: async (url: string) => {
        loads.push(url)
      }
    })
    const route = 'file:///index.html?win=secondary&watch=1&profile=work#/chat'
    installWindowRendererLifecycle(win, {
      kind,
      reloadMax: 0,
      callbacks: peerRendererCallbacks(win, route, () => {})
    })
    win.webContents.emit('render-process-gone', {}, { reason: visible ? 'crashed' : 'launch-failed' })
    assert.equal(win.isDestroyed(), !visible)
    if (visible) {
      assert.match(decodeURIComponent(loads[0]), /crashed/)
      win.webContents.emit('render-process-gone', {}, { reason: 'launch-failed' })
      assert.equal(loads.length, 1)
      win.webContents.emit('page-title-updated', { preventDefault: () => {} }, 'hermes-recovery:reload1')
      assert.equal(loads[1], route)
      win.webContents.emit('did-start-navigation', { isMainFrame: true, isSameDocument: false, url: route })
      win.webContents.emit('render-process-gone', {}, { reason: 'launch-failed' })
      assert.match(decodeURIComponent(loads[2]), /launch-failed/)
    } else {
      assert.equal(loads.length, 0)
    }
  }
})

test('a deferred reload that loses an unshown peer never destroys it twice', async () => {
  let destroys = 0
  const win = Object.assign(makeFakeWindow(), {
    isVisible: () => false,
    once: () => {},
    destroy: () => { destroys++ },
    loadURL: async () => {}
  })
  win.webContents.reload = () => {
    win.setDestroyed(true)
    throw new Error('Object has been destroyed')
  }
  installWindowRendererLifecycle(win, {
    kind: 'secondary',
    callbacks: peerRendererCallbacks(win, 'file:///index.html', () => {})
  })
  win.webContents.emit('render-process-gone', {}, { reason: 'crashed' })
  await flushDeferred()
  assert.equal(win.isDestroyed(), true)
  assert.equal(destroys, 0)
})

test('main renderer recovery stays bounded until a real main-frame retry', () => {
  const loads: string[] = []
  const win = Object.assign(makeFakeWindow(), { loadURL: async (url: string) => loads.push(url) })
  const recover = createRendererRecovery(win)
  installWindowRendererLifecycle(win, {
    kind: 'main',
    reloadMax: 0,
    reloadOnFailedLoad: true,
    callbacks: {
      log: () => {},
      onRendererTerminated: () => recover({ title: 'Terminated' }),
      onFailedLoadBudgetExhausted: () => recover({ title: 'Failed' })
    }
  })
  win.webContents.emit('render-process-gone', {}, { reason: 'launch-failed' })
  win.webContents.emit('did-start-navigation', { isMainFrame: true, isSameDocument: false, url: loads[0] })
  win.webContents.emit('did-fail-load', {}, -6, 'ERR_FILE_NOT_FOUND', loads[0], true)
  win.webContents.emit('render-process-gone', {}, { reason: 'launch-failed' })
  assert.equal(loads.length, 1)
  win.webContents.emit('did-start-navigation', { isMainFrame: true, isSameDocument: false, url: 'file:///index.html' })
  win.webContents.emit('render-process-gone', {}, { reason: 'launch-failed' })
  assert.equal(loads.length, 2)
})

test('onCrashLoopSuppressed fires when the budget trips (main sandbox-relaunch hook)', async () => {
  const win = makeFakeWindow()
  const suppressed: Array<{ reason?: string; exitCode?: number }> = []

  const { logs, options } = makeOptions(win, 'main', {
    reloadWindowMs: 60_000,
    reloadMax: 1,
    now: () => 1000,
    callbacks: {
      log: (message: string) => {
        logs.push(message)
      },
      reload: () => {
        win.webContents.reload()
      },
      onCrashLoopSuppressed: details => {
        suppressed.push({ reason: details?.reason, exitCode: details?.exitCode })
      }
    }
  })

  installWindowRendererLifecycle(win, options)

  win.webContents.emit('render-process-gone', {}, { reason: 'crashed', exitCode: 3 })
  await flushDeferred()
  assert.equal(win.reloadCalls.length, 1)
  assert.equal(suppressed.length, 0)

  win.webContents.emit('render-process-gone', {}, { reason: 'crashed', exitCode: 3 })
  await flushDeferred()

  assert.equal(win.reloadCalls.length, 1)
  assert.equal(suppressed.length, 1)
  assert.deepEqual(suppressed[0], { reason: 'crashed', exitCode: 3 })
  assert.match(logs[logs.length - 1], /suppressing reload/)

  // Expected teardown and non-recoverable reasons never trip the hook.
  win.setDestroyed(true)
  win.webContents.emit('render-process-gone', {}, { reason: 'killed', exitCode: 1 })
  win.webContents.emit('render-process-gone', {}, { reason: 'launch-failed', exitCode: 7 })
  assert.equal(suppressed.length, 1)
})

test('dispose removes every listener (no stacking on window recreation)', () => {
  const win = makeFakeWindow()
  const { logs, options } = makeOptions(win, 'secondary')

  const dispose = installWindowRendererLifecycle(win, options)
  const before = win.webContents.listenerCount('render-process-gone')

  dispose()
  win.webContents.emit('render-process-gone', {}, { reason: 'crashed', exitCode: 3 })

  assert.equal(win.reloadCalls.length, 0)
  assert.equal(logs.length, 0)
  assert.equal(win.webContents.listenerCount('render-process-gone'), before - 1)
})

// --- #95575: white-screen recovery for main-frame load failures -------------
// A torn renderer bundle (update replaced the app while its files were
// locked) or a missing index.html used to leave the primary window blank with
// only a desktop.log line. The policy below turns that into bounded
// auto-reload (transient failures self-heal) and, once the budget is
// exhausted, a VISIBLE error page instead of a silent white screen.

test('shouldReloadAfterFailedLoad reloads a real main-frame failure', () => {
  assert.deepEqual(shouldReloadAfterFailedLoad({ errorCode: -6, isMainFrame: true, recentReloadTimes: [] }), {
    reload: true
  })
  assert.deepEqual(shouldReloadAfterFailedLoad({ errorCode: -2, isMainFrame: true, recentReloadTimes: [] }), {
    reload: true
  })
})

test('shouldReloadAfterFailedLoad never reloads sub-frames or ERR_ABORTED', () => {
  // Sub-frame failures are page-internal noise.
  assert.deepEqual(shouldReloadAfterFailedLoad({ errorCode: -6, isMainFrame: false, recentReloadTimes: [] }), {
    reload: false,
    suppressedReason: 'unrecoverable-reason'
  })
  // -3 = ERR_ABORTED: the load was superseded (navigation/redirect), expected.
  assert.deepEqual(shouldReloadAfterFailedLoad({ errorCode: -3, isMainFrame: true, recentReloadTimes: [] }), {
    reload: false,
    suppressedReason: 'expected-teardown'
  })
})

test('shouldReloadAfterFailedLoad surfaces a visible error once the budget is exhausted', () => {
  const decision = shouldReloadAfterFailedLoad({
    errorCode: -6,
    isMainFrame: true,
    recentReloadTimes: [100, 50, 10],
    reloadWindowMs: 60_000,
    reloadMax: 3,
    now: () => 200
  })

  assert.deepEqual(decision, { reload: false, suppressedReason: 'crash-loop', surfaceError: true })
})

test('installWindowRendererLifecycle auto-reloads main-frame load failures when enabled', async () => {
  const win = makeFakeWindow()

  const { logs, options } = makeOptions(win, 'main', {
    reloadOnFailedLoad: true,
    reloadWindowMs: 60_000,
    reloadMax: 3,
    now: () => 1000
  })

  installWindowRendererLifecycle(win, options)
  win.webContents.emit('did-fail-load', {}, -6, 'ERR_FILE_NOT_FOUND', 'file:///dist/index.html', true)
  await flushDeferred()

  assert.equal(win.reloadCalls.length, 1)
  assert.match(logs[0], /\[renderer:main\] did-fail-load code=-6 url=file:\/\/\/dist\/index\.html/)
})

test('installWindowRendererLifecycle surfaces the error page after the reload budget trips', async () => {
  const win = makeFakeWindow()
  const surfaced: Array<{ errorCode?: number | string; url?: string }> = []

  const { logs, options } = makeOptions(win, 'main', {
    reloadOnFailedLoad: true,
    reloadWindowMs: 60_000,
    reloadMax: 1,
    now: () => 1000,
    callbacks: {
      log: (message: string) => {
        logs.push(message)
      },
      reload: () => {
        win.webContents.reload()
      },
      onFailedLoadBudgetExhausted: details => {
        surfaced.push({ errorCode: details?.errorCode, url: details?.url })
      }
    }
  })

  installWindowRendererLifecycle(win, options)

  // First failure reloads (budget = 1).
  win.webContents.emit('did-fail-load', {}, -6, 'ERR_FILE_NOT_FOUND', 'file:///dist/index.html', true)
  await flushDeferred()
  assert.equal(win.reloadCalls.length, 1)
  assert.equal(surfaced.length, 0)

  // Second failure within the window trips the budget → visible error.
  win.webContents.emit('did-fail-load', {}, -6, 'ERR_FILE_NOT_FOUND', 'file:///dist/index.html', true)
  await flushDeferred()

  assert.equal(win.reloadCalls.length, 1)
  assert.equal(surfaced.length, 1)
  assert.deepEqual(surfaced[0], { errorCode: -6, url: 'file:///dist/index.html' })
  assert.match(logs[logs.length - 1], /surfacing visible error instead of a blank window/)
})

test('load-failure reloads share the crash-loop budget with render-process-gone', async () => {
  const win = makeFakeWindow()

  const { options } = makeOptions(win, 'main', {
    reloadOnFailedLoad: true,
    reloadWindowMs: 60_000,
    reloadMax: 1,
    now: () => 1000
  })

  installWindowRendererLifecycle(win, options)

  // A crash spends the single budget slot…
  win.webContents.emit('render-process-gone', {}, { reason: 'crashed', exitCode: 3 })
  await flushDeferred()
  assert.equal(win.reloadCalls.length, 1)

  // …so the load failure that follows must NOT reload — it surfaces instead.
  win.webContents.emit('did-fail-load', {}, -6, 'ERR_FILE_NOT_FOUND', 'file:///dist/index.html', true)
  await flushDeferred()
  assert.equal(win.reloadCalls.length, 1)
})

test('ERR_ABORTED does not consume the load-failure budget', async () => {
  const win = makeFakeWindow()

  const { options } = makeOptions(win, 'main', {
    reloadOnFailedLoad: true,
    reloadWindowMs: 60_000,
    reloadMax: 1,
    now: () => 1000
  })

  installWindowRendererLifecycle(win, options)
  win.webContents.emit('did-fail-load', {}, -3, 'ERR_ABORTED', 'file:///dist/index.html', true)
  await flushDeferred()
  assert.equal(win.reloadCalls.length, 0)

  // A real failure still has its full budget.
  win.webContents.emit('did-fail-load', {}, -6, 'ERR_FILE_NOT_FOUND', 'file:///dist/index.html', true)
  await flushDeferred()
  assert.equal(win.reloadCalls.length, 1)
})

test('a live window whose renderer is killed reloads, then ends on the recovery hook once the budget is spent', async () => {
  // #85048: an external SIGTERM reports reason=killed on a still-live window.
  const terminated: any[] = []
  const win = makeFakeWindow()
  let nowMs = 1000

  const { options } = makeOptions(win, 'main', {
    reloadWindowMs: 60_000,
    reloadMax: 1,
    now: () => nowMs,
    callbacks: {
      log: () => undefined,
      reload: () => win.webContents.reload(),
      onRendererTerminated: (details: any) => {
        terminated.push(details)
      }
    }
  })

  installWindowRendererLifecycle(win, options)

  win.webContents.emit('render-process-gone', {}, { reason: 'killed', exitCode: 15 })
  await flushDeferred()
  assert.equal(win.reloadCalls.length, 1)
  assert.equal(terminated.length, 0)

  // Killed again inside the window: no reload loop, and not a silent dead window.
  win.webContents.emit('render-process-gone', {}, { reason: 'killed', exitCode: 15 })
  await flushDeferred()
  assert.equal(win.reloadCalls.length, 1)
  assert.deepEqual(terminated, [{ reason: 'killed', exitCode: 15 }])

  // An unrecoverable reason is surfaced without a reload (after the surface
  // cooldown: the previous surface was a moment ago).
  nowMs += 10_000
  win.webContents.emit('render-process-gone', {}, { reason: 'launch-failed', exitCode: 7 })
  await flushDeferred()
  assert.equal(win.reloadCalls.length, 1)
  assert.equal(terminated.length, 2)
})

test('a launch-failed cascade surfaces the recovery page once per cooldown window', async () => {
  // A renderer that cannot launch at all (e.g. the zygote was killed) fails
  // every load the recovery page starts, re-emitting render-process-gone with
  // the same reason: surfacing on every event is an unbounded hot loop.
  const terminated: any[] = []
  const win = makeFakeWindow()
  let nowMs = 10_000

  const { options } = makeOptions(win, 'main', {
    now: () => nowMs,
    callbacks: {
      log: () => undefined,
      reload: () => win.webContents.reload(),
      onRendererTerminated: (details: any) => {
        terminated.push(details)
      }
    }
  })

  installWindowRendererLifecycle(win, options)

  for (let attempt = 0; attempt < 100; attempt++) {
    win.webContents.emit('render-process-gone', {}, { reason: 'launch-failed', exitCode: 1002 })
  }
  await flushDeferred()
  assert.equal(terminated.length, 1)
  assert.equal(win.reloadCalls.length, 0)

  // Once the cooldown has passed the next failure surfaces the page again.
  nowMs += 10_000
  win.webContents.emit('render-process-gone', {}, { reason: 'launch-failed', exitCode: 1002 })
  assert.equal(terminated.length, 2)

  // A page that actually loaded ends the episode: the next loss surfaces at
  // once, without waiting out the cooldown.
  win.webContents.emit('did-finish-load')
  win.webContents.emit('render-process-gone', {}, { reason: 'launch-failed', exitCode: 1002 })
  assert.equal(terminated.length, 3)
})

test('a crash loop that also takes the recovery page runs each recovery hook once', async () => {
  const hooks: string[] = []
  const win = makeFakeWindow()

  const crash = () =>
    win.webContents.emit('render-process-gone', {}, { reason: 'crashed', exitCode: -1073740791 })

  // Both hooks may load an error page, whose renderer then crashes the same way.
  const loadPage = (hook: string) => {
    hooks.push(hook)

    if (hooks.length < 20) {
      crash()
    }
  }

  const { options } = makeOptions(win, 'main', {
    reloadMax: 0,
    now: () => 1000,
    callbacks: {
      log: () => undefined,
      reload: () => win.webContents.reload(),
      onCrashLoopSuppressed: () => loadPage('crash-loop'),
      onRendererTerminated: () => loadPage('terminated')
    }
  })

  installWindowRendererLifecycle(win, options)
  crash()
  await flushDeferred()
  assert.deepEqual(hooks, ['crash-loop', 'terminated'])
})

test('a killed renderer is never reloaded or surfaced after close or during an intentional quit', async () => {
  const terminated: any[] = []
  let quitting = false

  const makeWindow = (destroyed: boolean) => {
    const win = makeFakeWindow({ destroyed })

    const { options } = makeOptions(win, 'main', {
      isIntentionalTeardown: () => quitting,
      callbacks: {
        log: () => undefined,
        reload: () => win.webContents.reload(),
        onRendererTerminated: (details: any) => {
          terminated.push(details)
        }
      }
    })

    installWindowRendererLifecycle(win, options)

    return win
  }

  // Closed window: killed is expected teardown.
  const closed = makeWindow(true)
  closed.webContents.emit('render-process-gone', {}, { reason: 'killed', exitCode: 9 })

  // Quit / update handoff: the window can still report live while its renderer dies.
  quitting = true
  const live = makeWindow(false)
  live.webContents.emit('render-process-gone', {}, { reason: 'killed', exitCode: 9 })
  await flushDeferred()

  assert.equal(closed.reloadCalls.length, 0)
  assert.equal(live.reloadCalls.length, 0)
  assert.equal(terminated.length, 0)
})

test('onRendererGone observes a live-window renderer loss but never teardown, and cannot break recovery', async () => {
  const gone: unknown[] = []
  let quitting = false

  const makeWindow = () => {
    const win = makeFakeWindow()

    const { options } = makeOptions(win, 'main', {
      isIntentionalTeardown: () => quitting,
      onRendererGone: (reason: unknown) => {
        gone.push(reason)

        throw new Error('observer failure')
      }
    })

    installWindowRendererLifecycle(win, options)

    return win
  }

  const live = makeWindow()
  live.webContents.emit('render-process-gone', {}, { reason: 'crashed', exitCode: 3 })
  await flushDeferred()

  assert.deepEqual(gone, ['crashed'])
  assert.equal(live.reloadCalls.length, 1)

  const closed = makeWindow()
  closed.setDestroyed(true)
  closed.webContents.emit('render-process-gone', {}, { reason: 'killed', exitCode: 9 })

  quitting = true
  const tearingDown = makeWindow()
  tearingDown.webContents.emit('render-process-gone', {}, { reason: 'killed', exitCode: 9 })

  assert.deepEqual(gone, ['crashed'])
})
