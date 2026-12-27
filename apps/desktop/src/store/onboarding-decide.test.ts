// @vitest-environment jsdom
// Loaded once at collection, outside every test's budget: vi.resetModules() keeps each module's
// transformed code, so the fresh copy a test imports only re-evaluates it. Without this the first
// test pays the cold transform of the whole graph and times out on a loaded runner.
import './live-sync'
import './onboarding-intro'
import './onboarding-presence'
import './onboarding-run'
import './session'

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { OnboardingRequest } from './onboarding-run'

// The launch's due check runs once per module (`decision ??= …`), so every test loads a fresh copy.
async function freshStores() {
  vi.resetModules()

  const [run, presence, intro, liveSync, session] = await Promise.all([
    import('./onboarding-run'),
    import('./onboarding-presence'),
    import('./onboarding-intro'),
    import('./live-sync'),
    import('./session')
  ])

  const { $shellChoice } = await import('./shell-variant')
  $shellChoice.set(false)

  // SAFETY: factsSource reads only `mode`; a local connection skips the machine comparison.
  session.$connection.set({ mode: 'local' } as never)

  return { intro, liveSync, presence, run, session }
}

const ensureProfile = async (): Promise<void> => undefined
const resume = async (): Promise<void> => undefined

/** A requester that keeps the caller's deadline like the real gateway does, and answers
 *  `onboarding.state` only when the test says so. */
function slowBackend() {
  const calls: string[] = []
  let answer: (state: { eligible: boolean; run: boolean }) => void = () => undefined
  const firstState = new Promise<{ eligible: boolean; run: boolean }>(resolve => (answer = resolve))
  let stateReads = 0

  const request: OnboardingRequest = <T>(
    method: string,
    _params?: Parameters<OnboardingRequest>[1],
    timeoutMs?: number
  ): Promise<T> => {
    calls.push(method)

    const reply: Promise<unknown> =
      method === 'onboarding.state' && stateReads++ === 0
        ? firstState.then(state => ({ ...state, run_id: 'run-1', session_id: 'st-1' }))
        : Promise.resolve(
            method === 'onboarding.start'
              ? { resumed: false, run_id: 'run-1', session_id: 'rt-1', stored_session_id: 'st-1' }
              : { eligible: true, run: true, run_id: 'run-1', session_id: 'st-1' }
          )

    const deadline =
      timeoutMs && timeoutMs > 0
        ? new Promise<never>((_resolve, reject) => setTimeout(() => reject(new Error('request timed out')), timeoutMs))
        : null

    // SAFETY: the fake answers each method with its contract result shape.
    return (deadline ? Promise.race([reply, deadline]) : reply) as Promise<T>
  }

  return { answer, calls, request }
}

beforeEach(() => {
  vi.useFakeTimers()
  vi.stubGlobal('hermesDesktop', { localProfile: 'default' })
})

afterEach(() => {
  window.localStorage.clear()
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

describe('the launch due check', () => {
  it('keeps its answer for the next launch, and a run that starts takes it back', async () => {
    const { presence, run } = await freshStores()
    expect(presence.onboardingWasNotDue()).toBe(false)

    const backend = slowBackend()
    const decided = run.decideOnboarding(backend.request, resume, { ensureProfile })
    backend.answer({ eligible: true, run: false })
    await decided
    expect(presence.onboardingWasNotDue()).toBe(true)

    // Local machine's remembered answer never counts when launching onto a remote machine.
    vi.stubGlobal('hermesDesktop', { localProfile: null })
    expect(presence.onboardingWasNotDue()).toBe(false)
    vi.stubGlobal('hermesDesktop', { localProfile: 'default' })

    await run.startOnboarding(backend.request, resume, { ensureProfile, rerun: true })
    expect(presence.onboardingWasNotDue()).toBe(false)
  })

  it('waits for a slow answer with no client deadline and still opens onboarding', async () => {
    const { run } = await freshStores()
    const backend = slowBackend()

    const decided = run.decideOnboarding(backend.request, resume, { ensureProfile })
    await vi.advanceTimersByTimeAsync(10_000)
    backend.answer({ eligible: true, run: true })
    await decided

    expect(backend.calls).toContain('onboarding.start')
  })

  it('offers Continue a budget after gateway.ready, and a late due answer after it opens nothing', async () => {
    const { intro, liveSync, presence, run } = await freshStores()
    const backend = slowBackend()

    const decided = run.decideOnboarding(backend.request, resume, { ensureProfile })
    // The socket opened 5 s before the backend said ready; the budget counts from ready.
    await vi.advanceTimersByTimeAsync(5_000)
    liveSync.noteGatewayReady()
    await vi.advanceTimersByTimeAsync(14_000)
    expect(intro.$decideExit.get()).toBeNull()

    await vi.advanceTimersByTimeAsync(1_000)
    intro.$decideExit.get()?.()

    expect(presence.$onboardingDecided.get()).toBe(true)
    expect(intro.$decideExit.get()).toBeNull()

    backend.answer({ eligible: true, run: true })
    await decided

    expect(backend.calls).toEqual(['onboarding.state'])
  })

  it('resets a skipped decision before a local check runs, and keeps a real local decision latched', async () => {
    const { presence, run } = await freshStores()
    const backend = slowBackend()

    presence.markOnboardingDecided()
    expect(presence.$onboardingDecided.get()).toBe(true)

    run.resetPendingOnboardingDecision()
    expect(presence.$onboardingDecided.get()).toBe(false)

    const decided = run.decideOnboarding(backend.request, resume, { ensureProfile })
    backend.answer({ eligible: false, run: false })
    await decided

    expect(presence.$onboardingDecided.get()).toBe(true)
    run.resetPendingOnboardingDecision()
    expect(presence.$onboardingDecided.get()).toBe(true)
  })

  it('does not let a remote setup-guide rerun or remote write clear the local start hint', async () => {
    const { presence, session } = await freshStores()
    const [{ $shellChoice }, guide] = await Promise.all([import('./shell-variant'), import('./setup-guide')])
    $shellChoice.set(true)

    presence.rememberOnboardingDue(false)
    expect(presence.onboardingWasNotDue()).toBe(true)

    const request = vi.fn(async (method: string) => ({ run: method === 'onboarding.set_run' }))

    // Remote launch (localProfile: null).
    vi.stubGlobal('hermesDesktop', { localProfile: null })
    session.setConnection({
      baseUrl: 'https://remote.example',
      connectionId: 'remote',
      mode: 'remote',
      profile: 'default'
    } as never)
    expect(await guide.startOnboarding(request as never, { connectionId: 'remote', profile: 'default' })).toBe(true)

    // Local launch targeting a remote registry connection.
    vi.stubGlobal('hermesDesktop', { localProfile: 'default' })
    expect(await guide.startOnboarding(request as never, { connectionId: 'remote', profile: 'default' })).toBe(true)

    // Local launch currently viewing an id-less direct remote connection.
    session.setConnection({ baseUrl: 'https://direct.example', mode: 'remote', profile: 'default' } as never)
    presence.rememberOnboardingDue(true)

    session.setConnection({ connectionId: 'local', mode: 'local', profile: 'default' } as never)
    expect(presence.onboardingWasNotDue()).toBe(true)

    // Rerunning the guide on the local connection itself still clears the local hint.
    expect(await guide.startOnboarding(request as never, { connectionId: 'local', profile: 'default' })).toBe(true)
    expect(presence.onboardingWasNotDue()).toBe(false)
  })
})
