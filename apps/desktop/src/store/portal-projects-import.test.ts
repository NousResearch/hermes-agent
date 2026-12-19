// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type * as SessionsApi from '@/api/sessions'
import type * as GatewayStore from '@/store/gateway'

const getSessionMutationSnapshot = vi.fn()
const setSessionProjectMembershipRemote = vi.fn()
const requestGatewayForAgent = vi.fn().mockResolvedValue({ projects: [] })

vi.mock('@/api/sessions', async importOriginal => ({
  ...(await importOriginal<typeof SessionsApi>()),
  getSessionMutationSnapshot: (...args: unknown[]) => getSessionMutationSnapshot(...args),
  setSessionProjectMembershipRemote: (...args: unknown[]) => setSessionProjectMembershipRemote(...args)
}))
vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof GatewayStore>()),
  activeGatewayConnectionId: () => null,
  requestGatewayForAgent: (...args: unknown[]) => requestGatewayForAgent(...args)
}))

import { portalProjectsCopy } from '@/app/chat/sidebar/portal/portal-projects-copy'
import { registerAppLocale } from '@/i18n/registry'
import { setRuntimeI18nLocale } from '@/i18n/runtime'
import { $notifications } from '@/store/notifications'
import {
  $portalAgentProjects,
  $portalOptimisticSessionProject,
  $portalProjectBackendSupport,
  $portalProjectImportDismissed,
  agentPortalProjectsFor,
  createPortalProject,
  DETACHED_PORTAL_PROJECT,
  dismissPortalProjectImport,
  legacyPortalProjectImportCandidates,
  mergeBackendPortalProjects,
  moveSessionToPortalProject,
  portalOptimisticKey,
  recordPortalBackendProjectSupport,
  setPortalProjectSessionsLoaded
} from '@/store/portal-projects'
import { $portalCarriedSessions, visiblePortalCarriedRows } from '@/store/portal-projects-carried'
import { importLegacyPortalProjectMemberships } from '@/store/portal-projects-import'
import {
  createPortalProjectSynced,
  deletePortalProjectSynced,
  moveSessionToPortalProjectSynced,
  persistPortalSessionMembership
} from '@/store/portal-projects-sync'
import { $sessions } from '@/store/session'

const owner = { connectionId: null, profile: 'hermes-contributor' }

beforeEach(() => {
  window.localStorage.clear()
  $portalAgentProjects.set({})
  $portalProjectBackendSupport.set({})
  $portalProjectImportDismissed.set({})
  $sessions.set([])
  getSessionMutationSnapshot.mockReset()
  setSessionProjectMembershipRemote.mockReset()
  requestGatewayForAgent.mockReset().mockResolvedValue({ projects: [] })
})

describe('legacy localStorage project membership import', () => {
  it('fences every candidate on its exact mutation-snapshot revision, skips non-null/404, and preserves conflicts/transient errors', async () => {
    recordPortalBackendProjectSupport(owner, true)
    mergeBackendPortalProjects(owner, [
      { id: 'p_bundles', name: 'Bundles' },
      { id: 'p_webapp', name: 'Webapp UI/UX' }
    ])

    // Seed 6 legacy localStorage filings (including sessions NOT in $sessions page 1):
    // - s-import: backend NULL -> should import with exact snapshot revision & generation
    // - s-detach: local "" and backend NULL -> should import { state: 'detached' }
    // - s-already: backend already assigned 'p_webapp' -> skip & clear local entry
    // - s-deleted: backend exists: false -> skip & clear local entry
    // - s-conflict: backend NULL at snapshot time, but PATCH gets 409 revision_conflict -> NEVER refetch fence; keep local entry
    // - s-transient: PATCH fails with 503 -> keep local entry for later retry
    moveSessionToPortalProject(owner, 's-import', 'p_bundles')
    moveSessionToPortalProject(owner, 's-detach', null, { detach: true })
    moveSessionToPortalProject(owner, 's-already', 'p_bundles')
    moveSessionToPortalProject(owner, 's-deleted', 'p_bundles')
    moveSessionToPortalProject(owner, 's-conflict', 'p_bundles')
    moveSessionToPortalProject(owner, 's-transient', 'p_webapp')

    // Only s-import is loaded in $sessions page 1; the other 5 are older than page 1.
    $sessions.set([{ id: 's-import', profile: 'hermes-contributor', project_id: null, started_at: 1 } as never])

    const candidates = legacyPortalProjectImportCandidates(
      agentPortalProjectsFor($portalAgentProjects.get(), owner),
      true
    )

    expect(candidates).toHaveLength(6)

    getSessionMutationSnapshot.mockImplementation(async (sid: string) => {
      switch (sid) {
        case 's-import':
          return { exists: true, project_id: null, runtime_generation: 3, runtime_revision: 7, session_id: sid }

        case 's-detach':
          return { exists: true, project_id: null, runtime_generation: null, runtime_revision: 4, session_id: sid }

        case 's-already':
          return { exists: true, project_id: 'p_webapp', runtime_generation: 1, runtime_revision: 2, session_id: sid }

        case 's-deleted':
          return { exists: false, project_id: null, runtime_generation: null, runtime_revision: 0, session_id: sid }

        case 's-conflict':
          return { exists: true, project_id: null, runtime_generation: 2, runtime_revision: 9, session_id: sid }

        case 's-transient':
          return { exists: true, project_id: null, runtime_generation: 1, runtime_revision: 5, session_id: sid }

        default:
          throw new Error(`unexpected sid ${sid}`)
      }
    })

    setSessionProjectMembershipRemote.mockImplementation(async (sid: string, membership: unknown) => {
      if (sid === 's-import') {
        return { ok: true, project_id: 'p_bundles', revision: 8 }
      }

      if (sid === 's-detach') {
        return { ok: true, project_id: DETACHED_PORTAL_PROJECT, revision: 5 }
      }

      if (sid === 's-conflict') {
        throw new Error('409 revision_conflict')
      }

      if (sid === 's-transient') {
        throw new Error('503 storage_unavailable')
      }

      throw new Error(`unexpected write for ${sid}: ${JSON.stringify(membership)}`)
    })

    const summary = await importLegacyPortalProjectMemberships(owner, { silent: true })
    expect(summary).toEqual({ failed: 1, imported: 2, missing: 1, skipped: 2 })

    // Verify exact snapshot fence on s-import (revision 7, generation 3) and s-detach (revision 4, no generation).
    expect(setSessionProjectMembershipRemote).toHaveBeenCalledWith(
      's-import',
      { project_id: 'p_bundles', state: 'assigned' },
      { profile: 'hermes-contributor' },
      {
        identity: expect.objectContaining({
          expected_generation: 3,
          expected_revision: 7,
          request_id: expect.any(String)
        })
      }
    )
    expect(setSessionProjectMembershipRemote).toHaveBeenCalledWith(
      's-detach',
      { state: 'detached' },
      { profile: 'hermes-contributor' },
      {
        identity: expect.objectContaining({
          expected_revision: 4,
          request_id: expect.any(String)
        })
      }
    )
    // Snapshot was fetched ONCE per candidate (never re-fetched on s-conflict!).
    expect(getSessionMutationSnapshot).toHaveBeenCalledTimes(6)
    expect(setSessionProjectMembershipRemote).toHaveBeenCalledTimes(4)

    // Loaded $sessions row updated for s-import.
    expect($sessions.get()[0].project_id).toBe('p_bundles')

    // Settled entries (imported, already-non-null, deleted) cleared; conflict & transient kept intact.
    const remaining = agentPortalProjectsFor($portalAgentProjects.get(), owner).sessionProject
    expect(remaining).toEqual({
      's-conflict': 'p_bundles',
      's-transient': 'p_webapp'
    })
  })

  it('persists dismissal per owner without discarding unimported local entries', () => {
    recordPortalBackendProjectSupport(owner, true)
    mergeBackendPortalProjects(owner, [{ id: 'p_bundles', name: 'Bundles' }])
    moveSessionToPortalProject(owner, 's-1', 'p_bundles')

    dismissPortalProjectImport(owner)
    expect(Object.values($portalProjectImportDismissed.get())).toEqual([true])
    expect(agentPortalProjectsFor($portalAgentProjects.get(), owner).sessionProject).toEqual({ 's-1': 'p_bundles' })
  })
})

it('reports the import in the selected language', async () => {
  // French arrives as a language pack translating this module's `redesign.portalProjects` copy.
  const disposeFrench = registerAppLocale('fr', {
    translations: { 'redesign.portalProjects.importDone': '{0} classement(s) de projet synchronisé(s).' }
  })
  setRuntimeI18nLocale('fr')

  try {
    recordPortalBackendProjectSupport(owner, true)
    mergeBackendPortalProjects(owner, [{ id: 'p_bundles', name: 'Bundles' }])
    moveSessionToPortalProject(owner, 's-import', 'p_bundles')
    getSessionMutationSnapshot.mockResolvedValue({
      exists: true,
      project_id: null,
      runtime_generation: 0,
      runtime_revision: 1,
      session_id: 's-import'
    })
    setSessionProjectMembershipRemote.mockResolvedValue({ ok: true, project_id: 'p_bundles', revision: 2 })
    $notifications.set([])

    await importLegacyPortalProjectMemberships(owner)

    expect(portalProjectsCopy('fr').importDone(1)).toBe('1 classement(s) de projet synchronisé(s).')
    expect($notifications.get().map(item => item.message)).toContain(portalProjectsCopy('fr').importDone(1))
  } finally {
    setRuntimeI18nLocale('en')
    disposeFrench()
  }
})

// The candidate list is read once, when the import starts. A move made while it runs owns the
// chat's filing from then on: the import must neither write the old filing over it nor clear it.
describe('a legacy detach of a chat older than the loaded window', () => {
  it('keeps its row when its backend project refreshes before the import replies', async () => {
    $portalCarriedSessions.set({})
    recordPortalBackendProjectSupport(owner, true)
    mergeBackendPortalProjects(owner, [{ id: 'p_backend', name: 'Backend' }])
    moveSessionToPortalProject(owner, 's-old', null, { detach: true })
    const older = { id: 's-old', profile: owner.profile, project_id: null, started_at: 1, title: 'Older' } as never
    setPortalProjectSessionsLoaded(owner, 'p_backend', [older], ['s-old'], 1)
    getSessionMutationSnapshot.mockResolvedValue({
      exists: true,
      project_id: null,
      runtime_generation: 1,
      runtime_revision: 5,
      session_id: 's-old'
    })

    let reply: (value: unknown) => void = () => {}

    setSessionProjectMembershipRemote.mockReturnValue(
      new Promise(resolve => {
        reply = resolve
      })
    )
    const importing = importLegacyPortalProjectMemberships(owner, { silent: true })
    await vi.waitFor(() => expect(setSessionProjectMembershipRemote).toHaveBeenCalled())
    // The backend committed the detach, and a live refresh of the project no longer lists the chat.
    setPortalProjectSessionsLoaded(owner, 'p_backend', [], [], 0)
    reply({ ok: true, project_id: DETACHED_PORTAL_PROJECT, revision: 6 })
    await importing

    expect(visiblePortalCarriedRows($portalCarriedSessions.get())).toEqual([
      expect.objectContaining({ id: 's-old', project_id: DETACHED_PORTAL_PROJECT })
    ])
  })
})

describe('a move made while the legacy import runs', () => {
  const snapshot = { exists: true, project_id: null, runtime_generation: 1, runtime_revision: 5, session_id: 's-1' }

  function seed() {
    recordPortalBackendProjectSupport(owner, true)
    mergeBackendPortalProjects(owner, [{ id: 'p_bundles', name: 'Bundles' }])
    moveSessionToPortalProject(owner, 's-1', 'p_bundles')
    $sessions.set([{ id: 's-1', profile: 'hermes-contributor', project_id: null, started_at: 1 } as never])

    return createPortalProject(owner, 'Local')!.project
  }

  it('is not overwritten when it lands while the import reads that chat', async () => {
    const local = seed()

    let release: (value: unknown) => void = () => {}
    getSessionMutationSnapshot.mockReturnValue(
      new Promise(resolve => {
        release = resolve
      })
    )
    setSessionProjectMembershipRemote.mockResolvedValue({ ok: true, project_id: null, revision: 6 })

    const importing = importLegacyPortalProjectMemberships(owner, { silent: true })
    await vi.waitFor(() => expect(getSessionMutationSnapshot).toHaveBeenCalled())
    await moveSessionToPortalProjectSynced(owner, 's-1', local)
    release(snapshot)
    await importing

    expect(setSessionProjectMembershipRemote).not.toHaveBeenCalledWith(
      's-1',
      expect.objectContaining({ state: 'assigned' }),
      expect.anything(),
      expect.anything()
    )
    expect(agentPortalProjectsFor($portalAgentProjects.get(), owner).sessionProject['s-1']).toBe(local.id)
  })

  it('is not overwritten while its own write is still in flight when the import reads that chat', async () => {
    const local = seed()
    getSessionMutationSnapshot.mockResolvedValue(snapshot)

    let landMove: (value: unknown) => void = () => {}
    setSessionProjectMembershipRemote.mockImplementation((_sid: string, membership: { state: string }) =>
      membership.state === 'auto'
        ? new Promise(resolve => {
            landMove = resolve
          })
        : Promise.resolve({ ok: true, project_id: 'p_bundles', revision: 7 })
    )

    const moving = moveSessionToPortalProjectSynced(owner, 's-1', local)
    await vi.waitFor(() => expect(setSessionProjectMembershipRemote).toHaveBeenCalledTimes(1))
    await importLegacyPortalProjectMemberships(owner, { silent: true })
    landMove({ ok: true, project_id: null, revision: 6 })
    await moving

    expect(setSessionProjectMembershipRemote).toHaveBeenCalledTimes(1)
    expect(agentPortalProjectsFor($portalAgentProjects.get(), owner).sessionProject['s-1']).toBe(local.id)
  })

  it("applies the import's confirmed filing when the move pending at its reply is then refused", async () => {
    const local = seed()
    getSessionMutationSnapshot.mockResolvedValue(snapshot)

    let landImport: (value: unknown) => void = () => {}

    let refuseMove: (error: Error) => void = () => {}

    setSessionProjectMembershipRemote.mockImplementation(
      (_sid: string, membership: { state: string }) =>
        new Promise((resolve, reject) => {
          if (membership.state === 'assigned') {
            landImport = resolve
          } else {
            refuseMove = reject
          }
        })
    )

    const importing = importLegacyPortalProjectMemberships(owner, { silent: true })
    await vi.waitFor(() => expect(setSessionProjectMembershipRemote).toHaveBeenCalledTimes(1))
    const moving = moveSessionToPortalProjectSynced(owner, 's-1', local)
    await vi.waitFor(() => expect(setSessionProjectMembershipRemote).toHaveBeenCalledTimes(2))
    landImport({ ok: true, project_id: 'p_bundles', revision: 6 })
    await importing
    refuseMove(new Error('409 revision_conflict'))

    expect(await moving).toBe(false)
    expect($sessions.get()[0]?.project_id).toBe('p_bundles')
  })

  it("does not let the import's reply replace a newer write this window already applied", async () => {
    seed()
    getSessionMutationSnapshot.mockResolvedValue(snapshot)
    // The post-write project sync must keep listing the imported project, or it drops the filing.
    requestGatewayForAgent.mockImplementation(async (_connection: unknown, _profile: unknown, method: string) =>
      method === 'projects.list' ? { projects: [{ id: 'p_bundles', name: 'Bundles' }] } : { projects: [] }
    )

    const replies: Record<string, { reject: (error: Error) => void; resolve: (value: unknown) => void }> = {}
    setSessionProjectMembershipRemote.mockImplementation(
      (_sid: string, membership: { project_id?: string }) =>
        new Promise((resolve, reject) => {
          replies[membership.project_id ?? 'auto'] = { reject, resolve }
        })
    )

    const importing = importLegacyPortalProjectMemberships(owner, { silent: true })
    await vi.waitFor(() => expect(replies.p_bundles).toBeDefined())
    const older = persistPortalSessionMembership(owner, 's-1', { project_id: 'p_a', state: 'assigned' })
    const newer = persistPortalSessionMembership(owner, 's-1', { project_id: 'p_b', state: 'assigned' })
    await vi.waitFor(() => expect(replies.p_b).toBeDefined())
    replies.p_a.resolve({ ok: true, project_id: 'p_a', revision: 8 })
    await older
    replies.p_bundles.resolve({ ok: true, project_id: 'p_bundles', revision: 6 })
    await importing
    replies.p_b.reject(new Error('409 revision_conflict'))
    await newer

    expect($sessions.get()[0]?.project_id).toBe('p_a')
  })

  it("keeps the import's filing over an older receipt that a pending move replays after it", async () => {
    const local = seed()
    // A local-only move's first attempt committed `auto` at revision 5 and timed out; the import read
    // that snapshot, so its write lands at 6 while the retried move is pending.
    getSessionMutationSnapshot.mockResolvedValue(snapshot)
    requestGatewayForAgent.mockImplementation(async (_connection: unknown, _profile: unknown, method: string) =>
      method === 'projects.list' ? { projects: [{ id: 'p_bundles', name: 'Bundles' }] } : { projects: [] }
    )

    const replies: Record<string, (value: unknown) => void> = {}

    setSessionProjectMembershipRemote.mockImplementation(
      (_sid: string, membership: { project_id?: string }) =>
        new Promise(resolve => {
          replies[membership.project_id ?? 'auto'] = resolve
        })
    )

    const importing = importLegacyPortalProjectMemberships(owner, { silent: true })
    await vi.waitFor(() => expect(replies.p_bundles).toBeDefined())
    const moving = moveSessionToPortalProjectSynced(owner, 's-1', local)
    await vi.waitFor(() => expect(replies.auto).toBeDefined())
    replies.p_bundles({ ok: true, project_id: 'p_bundles', revision: 6 })
    await importing
    // The retried move gets the first attempt's receipt back.
    replies.auto({ ok: true, project_id: null, revision: 5 })
    await moving

    expect($sessions.get()[0]?.project_id).toBe('p_bundles')
    expect(agentPortalProjectsFor($portalAgentProjects.get(), owner).sessionProject['s-1']).toBe('p_bundles')
  })

  it('does not settle a local-only filing that the landed import superseded', async () => {
    const local = seed()
    getSessionMutationSnapshot.mockResolvedValue(snapshot)
    requestGatewayForAgent.mockImplementation(async (_connection: unknown, _profile: unknown, method: string) =>
      method === 'projects.list' ? { projects: [{ id: 'p_bundles', name: 'Bundles' }] } : { projects: [] }
    )

    const replies: Record<string, { reject: (error: Error) => void; resolve: (value: unknown) => void }> = {}

    setSessionProjectMembershipRemote.mockImplementation(
      (_sid: string, membership: { project_id?: string }) =>
        new Promise((resolve, reject) => {
          replies[membership.project_id ?? 'auto'] = { reject, resolve }
        })
    )

    const importing = importLegacyPortalProjectMemberships(owner, { silent: true })
    await vi.waitFor(() => expect(replies.p_bundles).toBeDefined())
    const retried = moveSessionToPortalProjectSynced(owner, 's-1', local)
    await vi.waitFor(() => expect(replies.auto).toBeDefined())
    const later = persistPortalSessionMembership(owner, 's-1', { project_id: 'p_a', state: 'assigned' })
    await vi.waitFor(() => expect(replies.p_a).toBeDefined())
    // The retried local-only move's replayed receipt lands first, then the import's newer write.
    replies.auto.resolve({ ok: true, project_id: null, revision: 5 })
    await retried
    replies.p_bundles.resolve({ ok: true, project_id: 'p_bundles', revision: 6 })
    await importing
    replies.p_a.reject(new Error('409 revision_conflict'))
    await later

    expect(agentPortalProjectsFor($portalAgentProjects.get(), owner).sessionProject['s-1']).toBe('p_bundles')
    expect($sessions.get()[0]?.project_id).toBe('p_bundles')
  })

  it("keeps the import's newer filing when the remaining move is refused before the import replies", async () => {
    const local = seed()
    getSessionMutationSnapshot.mockResolvedValue(snapshot)
    requestGatewayForAgent.mockImplementation(async (_connection: unknown, _profile: unknown, method: string) =>
      method === 'projects.list' ? { projects: [{ id: 'p_bundles', name: 'Bundles' }] } : { projects: [] }
    )

    const replies: Record<string, { reject: (error: Error) => void; resolve: (value: unknown) => void }> = {}

    setSessionProjectMembershipRemote.mockImplementation(
      (_sid: string, membership: { project_id?: string }) =>
        new Promise((resolve, reject) => {
          replies[membership.project_id ?? 'auto'] = { reject, resolve }
        })
    )

    const importing = importLegacyPortalProjectMemberships(owner, { silent: true })
    await vi.waitFor(() => expect(replies.p_bundles).toBeDefined())
    const retried = moveSessionToPortalProjectSynced(owner, 's-1', local)
    await vi.waitFor(() => expect(replies.auto).toBeDefined())
    const later = persistPortalSessionMembership(owner, 's-1', { project_id: 'p_a', state: 'assigned' })
    await vi.waitFor(() => expect(replies.p_a).toBeDefined())
    replies.auto.resolve({ ok: true, project_id: null, revision: 5 })
    await retried
    // The import committed at 6, so the move fenced at 5 is refused before the import's reply arrives.
    replies.p_a.reject(new Error('409 revision_conflict'))
    await later
    replies.p_bundles.resolve({ ok: true, project_id: 'p_bundles', revision: 6 })
    await importing

    // The import landed, so its legacy entry is gone and the superseded local-only filing was never made.
    expect(agentPortalProjectsFor($portalAgentProjects.get(), owner).sessionProject['s-1']).toBeUndefined()
    expect($sessions.get()[0]?.project_id).toBe('p_bundles')
  })

  it("keeps the import's newer filing when a move's replayed receipt lands before the import replies", async () => {
    const local = seed()
    getSessionMutationSnapshot.mockResolvedValue(snapshot)
    requestGatewayForAgent.mockImplementation(async (_connection: unknown, _profile: unknown, method: string) =>
      method === 'projects.list' ? { projects: [{ id: 'p_bundles', name: 'Bundles' }] } : { projects: [] }
    )

    const replies: Record<string, (value: unknown) => void> = {}

    setSessionProjectMembershipRemote.mockImplementation(
      (_sid: string, membership: { project_id?: string }) =>
        new Promise(resolve => {
          replies[membership.project_id ?? 'auto'] = resolve
        })
    )

    const importing = importLegacyPortalProjectMemberships(owner, { silent: true })
    await vi.waitFor(() => expect(replies.p_bundles).toBeDefined())
    const retried = moveSessionToPortalProjectSynced(owner, 's-1', local)
    await vi.waitFor(() => expect(replies.auto).toBeDefined())
    replies.auto({ ok: true, project_id: null, revision: 5 })
    await retried
    replies.p_bundles({ ok: true, project_id: 'p_bundles', revision: 6 })
    await importing

    expect(agentPortalProjectsFor($portalAgentProjects.get(), owner).sessionProject['s-1']).toBeUndefined()
    expect($sessions.get()[0]?.project_id).toBe('p_bundles')
  })

  it("drops a refused latest move's pending filing when the import ends before an older move replies", async () => {
    seed()
    getSessionMutationSnapshot.mockResolvedValue(snapshot)
    requestGatewayForAgent.mockImplementation(async (_connection: unknown, _profile: unknown, method: string) =>
      method === 'projects.list' ? { projects: [{ id: 'p_bundles', name: 'Bundles' }] } : { projects: [] }
    )

    const replies: Record<string, { reject: (error: Error) => void; resolve: (value: unknown) => void }> = {}

    setSessionProjectMembershipRemote.mockImplementation(
      (_sid: string, membership: { project_id?: string }) =>
        new Promise((resolve, reject) => {
          replies[membership.project_id ?? 'auto'] = { reject, resolve }
        })
    )

    const importing = importLegacyPortalProjectMemberships(owner, { silent: true })
    await vi.waitFor(() => expect(replies.p_bundles).toBeDefined())
    const older = persistPortalSessionMembership(owner, 's-1', { project_id: 'p_a', state: 'assigned' })
    await vi.waitFor(() => expect(replies.p_a).toBeDefined())
    const latest = persistPortalSessionMembership(owner, 's-1', { project_id: 'p_b', state: 'assigned' })
    await vi.waitFor(() => expect(replies.p_b).toBeDefined())
    replies.p_b.reject(new Error('409 revision_conflict'))
    await latest
    replies.p_bundles.resolve({ ok: true, project_id: 'p_bundles', revision: 6 })
    await importing

    // Without the import this refusal would have settled at once; the older move is still in flight.
    expect($portalOptimisticSessionProject.get()[portalOptimisticKey(owner, 's-1')]).toBeUndefined()
    replies.p_a.reject(new Error('409 revision_conflict'))
    await older
  })

  it('keeps its filing and row when it lands while the import writes that chat', async () => {
    const local = seed()
    getSessionMutationSnapshot.mockResolvedValue(snapshot)

    let release: (value: unknown) => void = () => {}
    setSessionProjectMembershipRemote.mockImplementation((_sid: string, membership: { state: string }) =>
      membership.state === 'assigned'
        ? new Promise(resolve => {
            release = resolve
          })
        : Promise.resolve({ ok: true, project_id: null, revision: 7 })
    )

    const importing = importLegacyPortalProjectMemberships(owner, { silent: true })
    await vi.waitFor(() => expect(setSessionProjectMembershipRemote).toHaveBeenCalledTimes(1))
    await moveSessionToPortalProjectSynced(owner, 's-1', local)
    release({ ok: true, project_id: 'p_bundles', revision: 6 })
    await importing

    expect(agentPortalProjectsFor($portalAgentProjects.get(), owner).sessionProject['s-1']).toBe(local.id)
    expect($sessions.get()[0]?.project_id).toBeNull()
  })

  it('lets Create and move undo to the local-only project of a move that landed while the import writes that chat', async () => {
    const local = seed()
    getSessionMutationSnapshot.mockResolvedValue(snapshot)
    requestGatewayForAgent.mockImplementation(async (_connection: unknown, _profile: unknown, method: string) =>
      method === 'projects.create'
        ? { project: { id: 'p_new', name: 'New' } }
        : { projects: [{ id: 'p_bundles', name: 'Bundles' }] }
    )

    let landImport: (value: unknown) => void = () => {}
    let revision = 6
    setSessionProjectMembershipRemote.mockImplementation((_sid: string, membership: { project_id?: string }) =>
      membership.project_id === 'p_bundles'
        ? new Promise(resolve => {
            landImport = resolve
          })
        : Promise.resolve({ ok: true, project_id: membership.project_id ?? null, revision: ++revision })
    )

    const importing = importLegacyPortalProjectMemberships(owner, { silent: true })
    await vi.waitFor(() => expect(setSessionProjectMembershipRemote).toHaveBeenCalledTimes(1))
    expect(await moveSessionToPortalProjectSynced(owner, 's-1', local)).toBe(true)
    // The chat shows in the local-only project, so Create and move's Undo returns it there.
    const priorStoredProjectId = $sessions.get()[0]?.project_id
    const created = await createPortalProjectSynced(owner, 'New', { moveSessionId: 's-1' })
    landImport({ ok: true, project_id: 'p_bundles', revision: 6 })
    await importing
    // Create and move filed the chat in the new project, so only Undo can bring the local filing back.
    expect($sessions.get()[0]?.project_id).toBe('p_new')
    expect(agentPortalProjectsFor($portalAgentProjects.get(), owner).sessionProject['s-1']).toBeUndefined()

    deletePortalProjectSynced(owner, created!.project, {
      backendSupported: true,
      previousProjectId: created!.previousProjectId,
      previousStoredProjectId: priorStoredProjectId,
      sessionId: 's-1'
    })

    await vi.waitFor(() =>
      expect(agentPortalProjectsFor($portalAgentProjects.get(), owner).sessionProject['s-1']).toBe(local.id)
    )
  })
})
