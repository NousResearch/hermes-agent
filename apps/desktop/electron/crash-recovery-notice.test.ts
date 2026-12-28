import { describe, expect, it } from 'vitest'

import { createCrashRecoveryTracker, type RunStateStore } from './crash-recovery-notice'

function memoryStore(initial: string | null = null): RunStateStore & { text: string | null } {
  const store = {
    text: initial,
    read: () => store.text,
    write: (text: string) => {
      store.text = text
    }
  }

  return store
}

describe('crash recovery notice', () => {
  it('tells the next launch once when the previous run never reached a normal quit', () => {
    const store = memoryStore()
    const first = createCrashRecoveryTracker({ store, version: '1.0.0', now: () => 100 })

    first.beginRun()
    expect(first.take()).toEqual([])
    // Process dies here. An early Linux relaunch exits before tracking its own run.
    createCrashRecoveryTracker({ store, version: '1.0.1' }).markCleanExit()

    const second = createCrashRecoveryTracker({ store, version: '1.0.1', now: () => 200 })
    second.beginRun()
    expect(second.take()).toEqual([{ kind: 'previous-run-unclean', startedAt: 100, version: '1.0.0' }])
    expect(second.take()).toEqual([])

    second.markCleanExit()
    const third = createCrashRecoveryTracker({ store, version: '1.0.1' })
    third.beginRun()
    expect(third.take()).toEqual([])
  })

  it('does not call an update that replaced the running app a crash, but still catches the next one', () => {
    const store = memoryStore()
    createCrashRecoveryTracker({ store, version: '1.0.6' }).beginRun()

    // The installer ended 1.0.6 without a quit, then reopened the app.
    const updated = createCrashRecoveryTracker({ store, version: '1.0.8', now: () => 300 })
    updated.beginRun(true)
    expect(updated.take()).toEqual([])

    const next = createCrashRecoveryTracker({ store, version: '1.0.8' })
    next.beginRun()
    expect(next.take()).toEqual([{ kind: 'previous-run-unclean', startedAt: 300, version: '1.0.8' }])
  })

  it('records a recovered renderer once and ignores deliberate teardown reasons', () => {
    const tracker = createCrashRecoveryTracker({ store: memoryStore('garbage'), version: '1.0.0', now: () => 5 })

    tracker.beginRun()
    tracker.recordRendererGone('clean-exit')
    tracker.recordRendererGone('launch-failed')
    expect(tracker.take()).toEqual([])

    tracker.recordRendererGone('crashed')
    tracker.recordRendererGone('killed')
    expect(tracker.take()).toEqual([{ kind: 'renderer-recovered', reason: 'killed', at: 5 }])
    expect(tracker.take()).toEqual([])
  })
})
