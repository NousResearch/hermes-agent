import { describe, expect, it } from 'vitest'

import { waitForUpdateClearance } from './update-gate'
import { createUpdateWaitGuard, UPDATE_WAIT_SUPERSEDED_MESSAGE } from './update-wait-guard'

describe('update wait guard', () => {
  it('cancels the wait a newer wait replaces, and only that one', () => {
    const guard = createUpdateWaitGuard()
    const first = guard.begin()
    const second = guard.begin()

    expect(first.signal.aborted).toBe(true)
    expect(first.superseded()).toBe(true)
    expect((first.signal.reason as Error).message).toBe(UPDATE_WAIT_SUPERSEDED_MESSAGE)
    expect(second.signal.aborted).toBe(false)
    expect(second.superseded()).toBe(false)
  })

  it('stacks of waits (Reset, then Repair) leave exactly one live', () => {
    const guard = createUpdateWaitGuard()
    const waits = [guard.begin(), guard.begin(), guard.begin(), guard.begin()]

    expect(waits.filter(wait => !wait.signal.aborted)).toEqual([waits[3]])
    expect(waits.slice(0, 3).every(wait => wait.superseded())).toBe(true)
  })

  it('a finished wait leaves nothing for the next one to cancel', () => {
    const guard = createUpdateWaitGuard()
    const first = guard.begin()

    first.release()
    expect(guard.active()).toBe(false)

    const second = guard.begin()

    expect(first.signal.aborted).toBe(false)
    expect(first.superseded()).toBe(false)
    expect(guard.active()).toBe(true)
    second.release()
    expect(guard.active()).toBe(false)
  })

  it('a superseded wait releasing late does not clear the live one', () => {
    const guard = createUpdateWaitGuard()
    const first = guard.begin()
    const second = guard.begin()

    first.release()
    expect(guard.active()).toBe(true)
    second.release()
    expect(guard.active()).toBe(false)
  })

  it('follows the parent signal: app shutdown aborts the live wait, not as superseded', () => {
    const guard = createUpdateWaitGuard()
    const shutdown = new AbortController()
    const wait = guard.begin(shutdown.signal)
    const reason = new Error('Hermes Desktop is quitting.')

    shutdown.abort(reason)

    expect(wait.signal.aborted).toBe(true)
    expect(wait.signal.reason).toBe(reason)
    expect(wait.superseded()).toBe(false)
  })

  it('a wait begun after shutdown starts out aborted', () => {
    const guard = createUpdateWaitGuard()
    const shutdown = new AbortController()

    shutdown.abort(new Error('quitting'))

    expect(guard.begin(shutdown.signal).signal.aborted).toBe(true)
  })

  // The failure this guard exists for: every parked start reached the relaunch step once the update ended.
  it('only the live wait gets past the gate when the update ends', async () => {
    const guard = createUpdateWaitGuard()
    let updating = true
    const finished: string[] = []
    const ticks: Array<() => void> = []

    const deps = { hasLiveMarker: () => updating, isUpdateInFlight: () => false, isHandoffActive: () => false }

    const park = (name: string) => {
      const wait = guard.begin()

      return waitForUpdateClearance(deps, {
        signal: wait.signal,
        timeoutMs: 60_000,
        pollMs: 1,
        sleep: () => new Promise<void>(resolve => ticks.push(resolve))
      }).then(outcome => {
        // What parkForUpdate does: a superseded wait stops here, before the relaunch step.
        if (!wait.superseded() && outcome !== 'cancelled') {
          finished.push(name)
        }

        return outcome
      })
    }

    const boot = park('boot')
    const reset = park('reset')
    const repair = park('repair')

    // Let every wait reach its first poll sleep before the update ends.
    await new Promise(resolve => setTimeout(resolve, 10))
    expect(ticks.length).toBeGreaterThan(0)
    updating = false
    ticks.splice(0).forEach(resolve => resolve())

    const outcomes = await Promise.all([boot, reset, repair])

    expect(outcomes).toEqual(['cancelled', 'cancelled', 'finished'])
    expect(finished).toEqual(['repair'])
  })
})
