import type { Session } from 'electron'
import { describe, expect, it, vi } from 'vitest'

import type { PreviewUblockExtension } from './preview-ublock'
import type { PreviewUblockRequestBlocker } from './preview-ublock-request-blocker'
import { createPreviewUblockSessions } from './preview-ublock-sessions'

function profileSession() {
  const loaded = new Set<string>()

  const session = {
    extensions: {
      loadExtension: async (path: string): Promise<PreviewUblockExtension> => {
        loaded.add(path)

        return { id: path, manifest: {}, path, url: 'chrome-extension://ublock' }
      },
      removeExtension: (id: string) => loaded.delete(id)
    }
  } as unknown as Session

  return { loaded, session }
}

function harness() {
  const active = new Map<Session, boolean>()

  const sessions = createPreviewUblockSessions({
    createBlocker: session =>
      ({
        dispose: () => active.delete(session),
        loadRules: () => true,
        setActive: (next: boolean) => active.set(session, next)
      }) as unknown as PreviewUblockRequestBlocker,
    log: vi.fn(),
    reconcile: async () => true
  })

  return { active, sessions }
}

describe('preview uBlock profile sessions', () => {
  it('filters each profile session, before or after enabling, and lets go when disabled', async () => {
    const { active, sessions } = harness()
    const early = profileSession()
    const late = profileSession()

    sessions.attach(early.session)
    expect(active.get(early.session)).toBe(false)

    sessions.sync('/ublock')
    sessions.attach(late.session)
    // Blocking is on before either extension load has settled.
    expect([active.get(early.session), active.get(late.session)]).toEqual([true, true])
    await Promise.all([sessions.ready(early.session), sessions.ready(late.session)])
    expect([[...early.loaded], [...late.loaded]]).toEqual([['/ublock'], ['/ublock']])

    sessions.sync(null)
    await Promise.all([sessions.ready(early.session), sessions.ready(late.session)])
    expect([active.get(early.session), active.get(late.session)]).toEqual([false, false])
    expect(early.loaded.size + late.loaded.size).toBe(0)
  })

  it('does not leave an extension behind when disabled during its load', async () => {
    const { sessions } = harness()
    const profile = profileSession()

    sessions.sync('/ublock')
    sessions.attach(profile.session)
    sessions.sync(null)
    await sessions.ready(profile.session)

    expect(profile.loaded.size).toBe(0)
  })
})
