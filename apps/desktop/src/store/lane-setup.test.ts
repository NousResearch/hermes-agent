// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

const calls: { path: string; body?: Record<string, unknown> }[] = []
let reply: (body?: Record<string, unknown>) => Promise<unknown> = () => Promise.resolve({ setup: null })

vi.mock('@/lib/desktop-git', () => ({
  laneSetupApi: () => (path: string, body?: Record<string, unknown>) => {
    calls.push({ body, path })

    return reply(body)
  }
}))

const { $laneSetup, laneSetupRetryCommand, laneSetupTargetKey, planLaneSetup, runLaneSetup } = await import(
  './lane-setup'
)
const { $notifications } = await import('./notifications')
const { $connectionsRegistry } = await import('./connection-registry-state')

const plan = (repoPath: string, owner?: { connectionId: string; profile: string }) => ({
  planId: 'plan-1',
  target: laneSetupTargetKey(repoPath, owner),
  tasks: [{ command: './prep.sh', status: 'ok' as const }]
})

describe('lane setup from the New worktree dialog', () => {
  beforeEach(() => {
    calls.length = 0
    $laneSetup.set({})
    $notifications.set([])
  })

  it('does not block the caller, then keeps a failed lane visibly not ready with a retry', async () => {
    let release: (value: unknown) => void = () => {}
    reply = () => new Promise(resolve => (release = resolve))
    const lane = '/repo/.worktrees/my lane'

    const done = runLaneSetup({ branch: 'my-lane', lane, plan: plan('/repo'), repoPath: '/repo' })

    // Returned before the backend answered: the session can open while setup runs.
    expect($laneSetup.get()[lane]).toEqual({ state: 'running' })
    expect(calls).toEqual([
      { body: { lane, path: '/repo', plan_id: 'plan-1', run: true }, path: '/api/git/worktree/setup' }
    ])

    release({
      setup: {
        project_root: lane,
        status: 'failed',
        tasks: [{ command: '/home/me/tools/prep.sh', returncode: 4, status: 'failed' }]
      }
    })
    await done

    const state = $laneSetup.get()[lane]
    expect(state).toMatchObject({ reason: 'prep.sh: failed (exit 4)', state: 'not_ready' })
    expect(state).toMatchObject({
      retry: "hermes --profile default hooks setup --phase worktree --project '/repo/.worktrees/my lane'"
    })
    // Only the setup door was called: no worktree removal, no cleanup.
    expect(calls.map(call => call.path)).toEqual(['/api/git/worktree/setup'])
    const card = $notifications.get().find(n => n.id === `lane-setup:${lane}`)
    expect(card).toMatchObject({ kind: 'warning', persistent: true })
    expect(card?.detail).toContain('Retry on this computer:')
  })

  it("names another gateway's host and profile in the retry, and never runs a plan made for another target", async () => {
    const studio = { connectionId: 'studio', profile: 'research' }
    $connectionsRegistry.set({ connections: [{ id: 'studio', kind: 'url', label: 'Studio' }], primary: 'local' } as never)
    reply = () => Promise.resolve({ setup: { project_root: '/l', status: 'failed', tasks: [{ command: 'a', status: 'failed' }] } })

    // Same repo path, but the plan was made for this window's gateway: nothing runs.
    expect(await runLaneSetup({ branch: 'l', lane: '/l', owner: studio, plan: plan('/repo'), repoPath: '/repo' })).toBeNull()
    expect(calls).toEqual([])

    await runLaneSetup({ branch: 'l', lane: '/l', owner: studio, plan: plan('/repo', studio), repoPath: '/repo' })
    expect($laneSetup.get()['/l']).toMatchObject({
      retry: 'hermes --profile research hooks setup --phase worktree --project /l'
    })
    const card = $notifications.get().find(n => n.id === 'lane-setup:/l')
    expect(card?.detail).toContain('Retry on Studio (remote host):')
    $connectionsRegistry.set(null)
  })

  it('reports an edited script as needing renewed approval and a clean run as ready', async () => {
    reply = () =>
      Promise.resolve({
        setup: { project_root: '/l', status: 'needs_consent', tasks: [{ command: './prep.sh', status: 'changed' }] }
      })
    await runLaneSetup({ branch: 'l', lane: '/l', plan: plan('/repo'), repoPath: '/repo' })
    expect($laneSetup.get()['/l']).toMatchObject({ reason: 'prep.sh: script changed since you approved it' })

    reply = () =>
      Promise.resolve({ setup: { project_root: '/k', status: 'ready', tasks: [{ command: 'a', status: 'ok' }] } })
    await runLaneSetup({ branch: 'k', lane: '/k', plan: plan('/repo'), repoPath: '/repo' })
    expect($laneSetup.get()['/k']).toEqual({ state: 'ready', tasks: 1 })
  })

  it('plans without running, and offers nothing without a plan id or on an older backend', async () => {
    const tasks = [{ command: 'a', status: 'ok' }]
    reply = () => Promise.resolve({ setup: { plan_id: 'p9', project_root: '/repo', status: 'plan', tasks } })
    expect(await planLaneSetup('/repo')).toMatchObject({ planId: 'p9', target: laneSetupTargetKey('/repo'), tasks })
    expect(calls[0].body).toMatchObject({ run: false })

    // A backend that cannot bind a run to the list shown gets no opt-in.
    reply = () => Promise.resolve({ setup: { project_root: '/repo', status: 'plan', tasks } })
    expect(await planLaneSetup('/repo')).toBeNull()

    reply = () => Promise.reject(new Error('404'))
    expect(await planLaneSetup('/repo')).toBeNull()
    expect(laneSetupRetryCommand('/plain/path', 'work')).toBe(
      'hermes --profile work hooks setup --phase worktree --project /plain/path'
    )
  })
})
