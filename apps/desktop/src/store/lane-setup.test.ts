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

const { $laneSetup, laneSetupRetryCommand, planLaneSetup, runLaneSetup } = await import('./lane-setup')
const { $notifications } = await import('./notifications')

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

    const done = runLaneSetup({ branch: 'my-lane', lane, repoPath: '/repo' })

    // Returned before the backend answered: the session can open while setup runs.
    expect($laneSetup.get()[lane]).toEqual({ state: 'running' })
    expect(calls).toEqual([{ body: { lane, path: '/repo', run: true }, path: '/api/git/worktree/setup' }])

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
    expect(state).toMatchObject({ retry: "hermes hooks setup --phase worktree --project '/repo/.worktrees/my lane'" })
    // Only the setup door was called: no worktree removal, no cleanup.
    expect(calls.map(call => call.path)).toEqual(['/api/git/worktree/setup'])
    const card = $notifications.get().find(n => n.id === `lane-setup:${lane}`)
    expect(card).toMatchObject({ kind: 'warning', persistent: true })
  })

  it('reports an edited script as needing renewed approval and a clean run as ready', async () => {
    reply = () =>
      Promise.resolve({
        setup: { project_root: '/l', status: 'needs_consent', tasks: [{ command: './prep.sh', status: 'changed' }] }
      })
    await runLaneSetup({ branch: 'l', lane: '/l', repoPath: '/repo' })
    expect($laneSetup.get()['/l']).toMatchObject({ reason: 'prep.sh: script changed since you approved it' })

    reply = () =>
      Promise.resolve({ setup: { project_root: '/k', status: 'ready', tasks: [{ command: 'a', status: 'ok' }] } })
    await runLaneSetup({ branch: 'k', lane: '/k', repoPath: '/repo' })
    expect($laneSetup.get()['/k']).toEqual({ state: 'ready', tasks: 1 })
  })

  it('plans without running and offers nothing on an older backend', async () => {
    reply = body =>
      Promise.resolve({
        setup: body?.run ? null : { project_root: '/repo', status: 'plan', tasks: [{ command: 'a', status: 'ok' }] }
      })
    expect(await planLaneSetup('/repo')).toHaveLength(1)
    expect(calls[0].body).toMatchObject({ run: false })

    reply = () => Promise.reject(new Error('404'))
    expect(await planLaneSetup('/repo')).toEqual([])
    expect(laneSetupRetryCommand('/plain/path')).toBe('hermes hooks setup --phase worktree --project /plain/path')
  })
})
