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

  it('records shutdown signals as an intended exit on Linux so a reboot is not reported as a crash', () => {
    for (const signal of ['SIGTERM', 'SIGHUP']) {
      const store = memoryStore()
      const listeners = new Map<string, () => void>()
      const exits: number[] = []
      const tracker = createCrashRecoveryTracker({
        store,
        version: '1.0.0',
        now: () => 100,
        platform: 'linux',
        onSignal: (name, listener) => void listeners.set(name, listener),
        exitProcess: code => void exits.push(code)
      })

      tracker.beginRun()
      listeners.get(signal)!()
      expect(exits).toEqual([0])

      // The next launch reads the marker the signal handler wrote: no notice.
      const next = createCrashRecoveryTracker({ store, version: '1.0.0', now: () => 200, onSignal: () => undefined })
      next.beginRun()
      expect(next.take()).toEqual([])
    }
  })

  it('leaves non-Linux platforms on their existing shutdown paths (no listener registered)', () => {
    const listeners = new Map<string, () => void>()
    const tracker = createCrashRecoveryTracker({
      store: memoryStore(),
      version: '1.0.0',
      platform: 'win32',
      onSignal: (name, listener) => void listeners.set(name, listener)
    })

    tracker.beginRun()
    expect(listeners.size).toBe(0)
  })
})
