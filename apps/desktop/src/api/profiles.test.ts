// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as AgentTransfer from '@/lib/agent-transfer'
import { transferAgent, undoTransfer } from '@/lib/agent-transfer'
import { $agentTransfers, startTransfer, transferKey, undoAgentTransfer } from '@/store/agent-transfer'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { gatewayState } from '@/store/gateway-registry-state'
import { $activeGatewayProfile } from '@/store/profile'
import { $profileRemoteOverrides, $profileRouteFacts } from '@/store/profile-remote-override'
import {
  forgetInstructionDrafts,
  instructionDraftSlot,
  keepInstructionDraft,
  readInstructionDraft
} from '@/store/project-instruction-drafts'
import { setRouteFacts } from '@/store/project-instruction-route.fixture'
import { activeProjectInstructionsOwner, projectInstructionsOwner } from '@/store/project-instructions'

import { $apiRequestScope, setApiRequestConnection, setApiRequestLocalMode } from './client'
import { createProfile, deleteProfile, PROFILE_CREATE_TIMEOUT_MS, renameProfile } from './profiles'

vi.mock('@/store/user-device', () => ({ forgetUserDeviceAgent: vi.fn() }))
vi.mock('@/lib/hermes-cloud-agents', () => ({ connectCloudAgent: async () => 'saved', transferRequest: vi.fn() }))
vi.mock('@/lib/agent-transfer', async importOriginal => ({
  ...(await importOriginal<typeof AgentTransfer>()),
  transferAgent: vi.fn(),
  undoTransfer: vi.fn()
}))

describe('profile transfer ownership', () => {
  const original = window.hermesDesktop
  const source = { connectionId: 'one', profile: 'work' }
  const connections = {
    list: async () => ({ connections: [{ id: 'one', kind: 'remote', url: 'https://source.example' }] })
  }
  beforeEach(() => {
    window.hermesDesktop = { connections } as unknown as Window['hermesDesktop']
  })
  const agent = {
    dashboardGatewayState: 'active',
    id: 'one',
    name: 'One',
    dashboardUrl: 'https://one.example',
    status: 'running'
  }
  const result = { gatewayDown: false, messagingOff: [], routinesPaused: 0, undoArchive: '/one.zip' }
  afterEach(() => {
    window.hermesDesktop = original
    setApiRequestConnection(null)
    setApiRequestLocalMode(false)
    $agentTransfers.set({})
  })

  it.each(['rename', 'delete', 'unqualified remote'])('matches explicit local ownership on %s', async action => {
    window.hermesDesktop = {
      connections,
      api: async () => ({ ok: true, name: 'renamed' })
    } as unknown as Window['hermesDesktop']
    const local = { connectionId: 'local', profile: 'work' }
    const ambient = { connectionId: null, profile: 'work' }
    setApiRequestLocalMode(action !== 'unqualified remote')
    vi.mocked(transferAgent).mockResolvedValueOnce(result)
    startTransfer(ambient, agent)
    const [oldKey] = Object.keys($agentTransfers.get())
    await vi.waitFor(() => expect($agentTransfers.get()[oldKey]?.status.kind).toBe('done'))
    if (action === 'rename') {
      await renameProfile('work', 'renamed', local)
      const moved = $agentTransfers.get()[transferKey({ ...local, profile: 'renamed' })]
      expect(moved?.points.get(agent.id)?.archive).toBe('/one.zip')
      expect(moved.source).toEqual({ ...ambient, profile: 'renamed' })
    } else {
      await deleteProfile('work', local)
      await createProfile({ name: 'work' }, local)
    }
    if (action === 'unqualified remote') {
      expect($agentTransfers.get()[oldKey]?.points.get(agent.id)?.archive).toBe('/one.zip')
    } else {
      expect($agentTransfers.get()[oldKey]).toBeUndefined()
    }
  })

  it.each(['rename', 'delete'])('keeps the target reserved during Undo across %s', async action => {
    window.hermesDesktop = {
      connections,
      api: async () => ({ ok: true, name: 'renamed' })
    } as unknown as Window['hermesDesktop']
    vi.mocked(transferAgent).mockResolvedValueOnce(result)
    startTransfer(source, agent)
    await vi.waitFor(() => expect($agentTransfers.get()[transferKey(source)].status.kind).toBe('done'))
    const pending = Promise.withResolvers<void>()
    vi.mocked(undoTransfer).mockReturnValueOnce(pending.promise)
    const finished = undoAgentTransfer($agentTransfers.get()[transferKey(source)])
    if (action === 'rename') {
      await renameProfile('work', 'renamed', source)
    } else {
      await deleteProfile('work', source)
    }
    startTransfer(source, agent)
    expect($agentTransfers.get()[transferKey(source)]).toBeUndefined()
    pending.resolve()
    await finished
    expect($agentTransfers.get()).toEqual({})
  })

  it.each(['rename', 'delete', 'other connection', 'pending rename'])('tracks Undo after %s', async action => {
    const pending = Promise.withResolvers<typeof result>()
    vi.mocked(transferAgent).mockReturnValueOnce(pending.promise)
    startTransfer(source, agent)
    if (action !== 'pending rename') {
      pending.resolve(result)
    }
    await vi.waitFor(() =>
      expect($agentTransfers.get()[transferKey(source)].status.kind).toBe(
        action === 'pending rename' ? 'working' : 'done'
      )
    )
    window.hermesDesktop = {
      connections,
      api: async () => ({ ok: true, name: 'renamed' })
    } as unknown as Window['hermesDesktop']
    setApiRequestConnection(action === 'other connection' ? 'two' : 'one')
    const change = action === 'delete' ? deleteProfile('work') : renameProfile('work', 'renamed')
    setApiRequestConnection('two')
    await change
    pending.resolve(result)
    const old = $agentTransfers.get()[transferKey(source)]
    if (action === 'other connection') {
      expect(old.points.get(agent.id)?.archive).toBe('/one.zip')
      return
    }
    if (action === 'delete') {
      await createProfile({ name: 'work' }, source)
    }
    expect($agentTransfers.get()[transferKey(source)]).toBeUndefined()
    if (action !== 'delete') {
      const owner = { ...source, profile: 'renamed' }
      await vi.waitFor(() => expect($agentTransfers.get()[transferKey(owner)]?.status.kind).toBe('done'))
      const moved = $agentTransfers.get()[transferKey(owner)]
      expect(moved.source).toEqual(owner)
      expect(moved.points.get(agent.id)?.archive).toBe('/one.zip')
    }
  })
})

describe('createProfile request timeout', () => {
  const originalDesktop = window.hermesDesktop

  afterEach(() => {
    window.hermesDesktop = originalDesktop
  })

  it('passes a timeout exceeding default-plugins preflight (120s) + skill seeding (60s)', async () => {
    const api = vi.fn(async () => ({ name: 'work', ok: true, path: '/tmp/work' }))
    window.hermesDesktop = { api } as unknown as Window['hermesDesktop']

    await createProfile({ name: 'work' })

    expect(PROFILE_CREATE_TIMEOUT_MS).toBeGreaterThanOrEqual(180_000)
    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({
        path: '/api/profiles',
        method: 'POST',
        body: { name: 'work' },
        timeoutMs: PROFILE_CREATE_TIMEOUT_MS
      })
    )
  })
})

describe('profile lifecycle and unsaved project instructions', () => {
  const original = window.hermesDesktop
  const draft = { base: { content: 'disk', revision: 'r1' }, content: 'unsaved' }
  const slot = (connectionId: null | string, profile: string) =>
    instructionDraftSlot({ connectionId, profile }, 'p', '/f')

  afterEach(() => {
    for (const connection of [null, 'local', 'box', 'one', 'two']) {
      forgetInstructionDrafts(connection)
    }
    window.hermesDesktop = original
  })

  it('preserves drafts when only the default agent display name changes', async () => {
    window.hermesDesktop = { api: async () => ({ ok: true, name: 'default' }) } as unknown as Window['hermesDesktop']
    keepInstructionDraft(slot('box', 'default'), draft)
    await renameProfile('default', 'Personal', { connectionId: 'box', profile: 'default' })
    expect(readInstructionDraft(slot('box', 'default'))).toEqual(draft)
  })

  it('clears drafts on the machine where creation started even if the window switches', async () => {
    window.hermesDesktop = { api: async () => ({ ok: true, name: 'work' }) } as unknown as Window['hermesDesktop']
    keepInstructionDraft(slot('one', 'work'), draft)
    keepInstructionDraft(slot('two', 'work'), draft)
    setApiRequestConnection('one')
    try {
      const creating = createProfile({ name: 'work' })
      setApiRequestConnection('two')
      await creating
      expect(readInstructionDraft(slot('two', 'work'))).toEqual(draft)
      expect(readInstructionDraft(slot('one', 'work'))).toBeUndefined()
    } finally {
      setApiRequestConnection(null)
    }
  })

  // The untagged (legacy) route is this machine only while it is local and `work` has no remote
  // override of its own; there it must meet the explicit 'local' owner, anywhere else stay apart
  // under the remote it reaches (concreteInstructionsConnection).
  it.each([
    { route: 'local', localMode: true, override: false, same: true, identity: 'local' },
    { route: 'global remote', localMode: false, override: false, same: false, identity: '@remote' },
    { route: 'per-profile remote override', localMode: true, override: true, same: false, identity: '@override:work' }
  ])('a $route untagged route owns drafts as this machine: $same', async ({ localMode, override, same, identity }) => {
    window.hermesDesktop = { api: async () => ({ ok: true, name: 'work' }) } as unknown as Window['hermesDesktop']
    setApiRequestLocalMode(localMode)
    $apiRequestScope.setKey('profile', 'work')
    $activeGatewayProfile.set('work')
    $profileRemoteOverrides.set(override ? { work: { host: 'box', url: 'https://box.example' } } : {})
    setRouteFacts({ globalRemote: !localMode })
    try {
      const owner = activeProjectInstructionsOwner()
      const windowSlot = instructionDraftSlot(owner, 'p', '/f')
      keepInstructionDraft(windowSlot, draft)
      expect(owner.connectionId).toBe(identity)
      // The fleet rail's "This device" row reopens the classic window's draft only on the same machine.
      expect(readInstructionDraft(slot('local', 'work'))).toEqual(same ? draft : undefined)

      keepInstructionDraft(slot('local', 'work'), { ...draft, content: 'this device' })
      await deleteProfile('work', 'work')
      expect(readInstructionDraft(slot('local', 'work'))).toEqual(
        localMode ? undefined : { ...draft, content: 'this device' }
      )
      // Untagged deletes go through the primary after teardown, not the target profile's override.
      expect(readInstructionDraft(windowSlot)).toEqual(override ? draft : undefined)

      if (!same && !override) {
        // That other machine's agent of the same name is untouched by a change on this one.
        keepInstructionDraft(slot(null, 'work'), draft)
        await deleteProfile('work', { connectionId: 'local', profile: 'work' })
        expect(readInstructionDraft(slot(null, 'work'))).toEqual(draft)
      }
    } finally {
      setApiRequestLocalMode(false)
      setApiRequestConnection(null)
      $apiRequestScope.setKey('profile', null)
      $activeGatewayProfile.set('default')
      $profileRemoteOverrides.set({})
      setRouteFacts({ globalRemote: false })
    }
  })

  it("an untagged rename renames the primary's agent, so it ends those drafts and keeps the override's", async () => {
    window.hermesDesktop = { api: async () => ({ ok: true, name: 'renamed' }) } as unknown as Window['hermesDesktop']
    setApiRequestLocalMode(true)
    // The window is on `work`, whose untagged route is its override: the rename still is not.
    $apiRequestScope.setKey('profile', 'work')
    $profileRemoteOverrides.set({ work: { host: 'box', url: 'https://box.example' } })
    setRouteFacts({ globalRemote: false })
    try {
      const overrideSlot = instructionDraftSlot(projectInstructionsOwner(null, 'work'), 'p', '/f')
      keepInstructionDraft(overrideSlot, { ...draft, content: 'override' })
      keepInstructionDraft(slot('local', 'work'), { ...draft, content: 'this machine' })

      // Electron sends it to the primary (profile-rename-routing), which renames this machine's `work`.
      await renameProfile('work', 'renamed')

      expect(readInstructionDraft(slot('local', 'work'))).toBeUndefined()
      expect(readInstructionDraft(overrideSlot)?.content).toBe('override')
    } finally {
      setApiRequestLocalMode(false)
      $apiRequestScope.setKey('profile', null)
      forgetInstructionDrafts('@override:work')
      $profileRemoteOverrides.set({})
      setRouteFacts({ globalRemote: false })
    }
  })

  // A "This device" delete reaches Electron's registry path, which dispatches it with no route
  // profile (profile-delete-routing): resolveRegistryLocalRoute judges `default`, so the DELETE
  // lands on the primary's route, not on wherever `work` itself would be routed.
  const localDeletes: {
    ends: string
    keeps: string
    localEntries: Record<string, true>
    override: string
    primary: 'local' | 'remote'
    setup: string
  }[] = [
    { setup: 'own override, local primary', override: 'work', localEntries: {}, primary: 'local', ends: 'local', keeps: '@override:work' },
    { setup: 'stored local entry, remote primary override', override: 'default', localEntries: { work: true }, primary: 'remote', ends: '@remote', keeps: 'local' }
  ]

  it.each(localDeletes)("an explicit 'local' delete ends the drafts where Electron sends it: $setup", async ({ override, localEntries, primary, ends, keeps }) => {
    window.hermesDesktop = { api: async () => ({ ok: true }) } as unknown as Window['hermesDesktop']
    setApiRequestLocalMode(primary === 'local')
    $primaryGatewayRoute.set({ connectionId: null, mode: primary })
    gatewayState().primaryProfile = 'default'
    $profileRemoteOverrides.set({ [override]: { host: 'box', url: 'https://box.example' } })
    setRouteFacts({ localEntries })
    try {
      keepInstructionDraft(slot(ends, 'work'), { ...draft, content: 'deleted' })
      keepInstructionDraft(slot(keeps, 'work'), { ...draft, content: 'kept' })

      await deleteProfile('work', { connectionId: 'local', profile: 'work' })

      expect(readInstructionDraft(slot(ends, 'work'))).toBeUndefined()
      expect(readInstructionDraft(slot(keeps, 'work'))?.content).toBe('kept')
    } finally {
      setApiRequestLocalMode(false)
      $primaryGatewayRoute.set({ connectionId: null, mode: null })
      $profileRemoteOverrides.set({})
      setRouteFacts()
      forgetInstructionDrafts(ends)
      forgetInstructionDrafts(keeps)
    }
  })

  // Without the profile rail nothing refreshes every profile: either nothing was read, or only a
  // cold read of `default` (ensureInstructionsRoute), which publishes no top-level answer.
  it.each(localDeletes.flatMap(row => (['unread', 'cold default read'] as const).map(rail => ({ ...row, rail }))))(
    "a hidden-rail explicit 'local' delete still ends the drafts where Electron sends it: $setup, $rail",
    async ({ override, localEntries, primary, ends, keeps, rail }) => {
      const order: string[] = []
      setApiRequestLocalMode(primary === 'local')
      $primaryGatewayRoute.set({ connectionId: null, mode: primary })
      gatewayState().primaryProfile = 'default'
      $profileRemoteOverrides.set({ [override]: { host: 'box', url: 'https://box.example' } })
      setRouteFacts({ localEntries })
      const route = $profileRouteFacts.get().routes.default
      $profileRouteFacts.set({ routes: rail === 'unread' ? {} : { default: route } })
      window.hermesDesktop = {
        api: vi.fn(async () => (order.push('delete'), { ok: true })),
        getConnectionConfig: vi.fn(async () => (order.push('read'), { instructionsRoute: route }))
      } as unknown as Window['hermesDesktop']
      try {
        keepInstructionDraft(slot(ends, 'work'), { ...draft, content: 'deleted' })
        keepInstructionDraft(slot(keeps, 'work'), { ...draft, content: 'kept' })

        await deleteProfile('work', { connectionId: 'local', profile: 'work' })

        expect(readInstructionDraft(slot(ends, 'work'))).toBeUndefined()
        expect(readInstructionDraft(slot(keeps, 'work'))?.content).toBe('kept')
        // Resolved before the request leaves, and only when no read has named it.
        expect(order).toEqual(rail === 'unread' ? ['read', 'delete'] : ['delete'])
      } finally {
        setApiRequestLocalMode(false)
        $primaryGatewayRoute.set({ connectionId: null, mode: null })
        $profileRemoteOverrides.set({})
        setRouteFacts()
        forgetInstructionDrafts(ends)
        forgetInstructionDrafts(keeps)
      }
    }
  )

  // A failed read, or a reply that lands after the routes moved, names no machine: neither one's
  // agent of that name loses its drafts on a guess.
  it.each(['failed read', 'late reply after a route move'])("a hidden-rail 'local' delete guesses no machine: %s", async kind => {
    setApiRequestLocalMode(true)
    $primaryGatewayRoute.set({ connectionId: null, mode: 'local' })
    gatewayState().primaryProfile = 'default'
    setRouteFacts()
    const route = $profileRouteFacts.get().routes.default
    $profileRouteFacts.set({ routes: {} })
    const getConnectionConfig = vi.fn(async () => {
      if (kind === 'failed read') {
        throw new Error('bridge down')
      }
      // The window's gateway moved while the read was in flight (refreshMovedProfileRoutes).
      $profileRouteFacts.set({ routes: {} })

      return { instructionsRoute: route }
    })
    window.hermesDesktop = { api: vi.fn(async () => ({ ok: true })), getConnectionConfig } as unknown as Window['hermesDesktop']
    try {
      keepInstructionDraft(slot('local', 'work'), draft)
      keepInstructionDraft(slot('@remote', 'work'), draft)

      await deleteProfile('work', { connectionId: 'local', profile: 'work' })

      expect(getConnectionConfig).toHaveBeenCalledWith('default')
      expect(readInstructionDraft(slot('local', 'work'))).toEqual(draft)
      expect(readInstructionDraft(slot('@remote', 'work'))).toEqual(draft)
    } finally {
      setApiRequestLocalMode(false)
      $primaryGatewayRoute.set({ connectionId: null, mode: null })
      setRouteFacts()
      forgetInstructionDrafts('local')
      forgetInstructionDrafts('@remote')
    }
  })

  it.each(['delete', 'create', 'rename'])('%s forgets only that agent drafts', async action => {
    window.hermesDesktop = {
      api: async () => ({ ok: true, name: action === 'rename' ? 'renamed' : 'work' })
    } as unknown as Window['hermesDesktop']
    keepInstructionDraft(slot('box', 'work'), draft)
    keepInstructionDraft(slot('box', 'home'), draft)
    keepInstructionDraft(slot('local', 'work'), draft)
    const scope = { connectionId: 'box', profile: 'work' }

    if (action === 'delete') {
      await deleteProfile('work', scope)
    } else if (action === 'create') {
      await createProfile({ name: 'work' }, scope)
    } else {
      await renameProfile('work', 'renamed', scope)
    }

    expect(readInstructionDraft(slot('box', 'work'))).toBeUndefined()
    expect(readInstructionDraft(slot('box', 'home'))).toEqual(draft)
    expect(readInstructionDraft(slot('local', 'work'))).toEqual(draft)
  })
})
