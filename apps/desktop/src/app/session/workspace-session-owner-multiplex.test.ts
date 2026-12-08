// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import {
  activeGatewayRoute,
  closeSecondaryGateways,
  configureGatewayRegistry,
  setPrimaryGateway,
  setPrimaryGatewayConnection
} from '@/store/gateway'
import {
  $activeGatewayProfile,
  $gatewaySwapTarget,
  $newChatProfile,
  $newChatRoute,
  ensureGatewayAgent,
  newSessionInAgent,
  resolveNewChatOwnerRoute
} from '@/store/profile'
import {
  $connection,
  $currentModel,
  $currentProvider,
  clearComposerSelectionOwner,
  getComposerSelectionScope,
  markComposerSelectionManual,
  setComposerSelectionOwner,
  setConnection,
  setCurrentModel,
  setCurrentProvider,
  setNewChatWorkspaceTarget
} from '@/store/session'
import { deferred } from '@/test/deferred'

import { desktopSessionCreateParams } from './hooks/use-session-actions/session-create-request'
import { startWorkspaceSession } from './workspace-session-target'

const makeSharedConn = (
  connectionId: string,
  profile: string,
  mode: 'local' | 'remote',
  extra: Partial<HermesConnection> = {}
): HermesConnection =>
  ({
    baseUrl: mode === 'local' ? 'http://127.0.0.1:8642' : 'https://cloud.example',
    connectionId,
    mode,
    profile,
    registryScoped: true,
    ...(mode === 'local' ? { sharedPrimary: true } : { sharedRemote: true }),
    token: 'tok',
    wsUrl: mode === 'local' ? 'ws://127.0.0.1:8642/ws' : 'wss://cloud.example/ws',
    ...extra
  }) as unknown as HermesConnection

describe('startWorkspaceSession multiplexed primary owner activation', () => {
  const originalDesktop = window.hermesDesktop
  let getConnectionFor: ReturnType<typeof vi.fn>
  let getConnection: ReturnType<typeof vi.fn>
  let primaryGateway: { connectionState: string; request: ReturnType<typeof vi.fn> }

  beforeEach(() => {
    window.localStorage.clear()
    primaryGateway = {
      connectionState: 'open',
      request: vi.fn(async () => ({}))
    }
    getConnectionFor = vi.fn(async ({ connectionId, profile }: { connectionId?: string; profile?: string }) =>
      makeSharedConn(connectionId || 'local', profile || 'default', connectionId === 'cloud-1' ? 'remote' : 'local')
    )
    getConnection = vi.fn(async (profile?: string) => makeSharedConn('local', profile || 'default', 'local'))

    window.hermesDesktop = {
      ...(originalDesktop ?? {}),
      getConnection,
      getConnectionFor,
      profile: {
        list: vi.fn(async () => ({ profiles: [{ name: 'default' }, { name: 'work' }] }))
      }
    } as never

    configureGatewayRegistry({
      activeConnectionId: () => $connection.get()?.connectionId ?? null,
      onActiveConnectionChanged: conn => setConnection(conn),
      onActiveRouteChanged: profile => $activeGatewayProfile.set(profile),
      onEvent: vi.fn()
    })
    setPrimaryGateway(primaryGateway as never, 'default')
    setPrimaryGatewayConnection(makeSharedConn('local', 'default', 'local'), 'default')
    setConnection(makeSharedConn('local', 'default', 'local'))
    setComposerSelectionOwner('local', 'default')
    $activeGatewayProfile.set('default')
    $gatewaySwapTarget.set(null)
    $newChatProfile.set(null)
    $newChatRoute.set(null)
    setNewChatWorkspaceTarget(undefined)
  })

  afterEach(() => {
    closeSecondaryGateways()
    setPrimaryGateway(null)
    setPrimaryGatewayConnection(null)
    clearComposerSelectionOwner()
    setConnection(null)
    $activeGatewayProfile.set('default')
    $gatewaySwapTarget.set(null)
    $newChatProfile.set(null)
    $newChatRoute.set(null)
    setNewChatWorkspaceTarget(undefined)
    window.hermesDesktop = originalDesktop
    window.localStorage.clear()
    vi.restoreAllMocks()
  })

  it.each([
    { connectionId: 'local', mode: 'local' as const, label: 'sharedPrimary local gateway' },
    { connectionId: 'cloud-1', mode: 'remote' as const, label: 'sharedRemote primary gateway' }
  ])(
    're-homes work -> default project drafts on a $label without leaking work’s model',
    async ({ connectionId, mode }) => {
      const defaultConn = makeSharedConn(connectionId, 'default', mode)
      setPrimaryGatewayConnection(defaultConn, 'default')
      setConnection(defaultConn)
      setComposerSelectionOwner(connectionId, 'default')

      await ensureGatewayAgent(connectionId, 'work')
      expect($activeGatewayProfile.get()).toBe('work')
      expect(getComposerSelectionScope()).toBe(`.registry.${connectionId}.work`)
      // Primary socket stays active on 'default' while 'work' rides it.
      expect(activeGatewayRoute()).toEqual({ connectionId, profile: 'default' })

      setCurrentModel('work-manual-model')
      setCurrentProvider('work-manual-provider')
      markComposerSelectionManual()

      // Immediate Send before activation must not ship work's manual model to default.
      const immediateParams = await desktopSessionCreateParams('/repos/default-proj', {
        connectionId,
        profile: 'default'
      })
      expect(immediateParams).not.toHaveProperty('model')
      expect(immediateParams).not.toHaveProperty('provider')

      // Return to work and verify clicking "New chat in ..." on default's project activates default before Send.
      await ensureGatewayAgent(connectionId, 'work')
      setCurrentModel('work-manual-model')
      setCurrentProvider('work-manual-provider')
      markComposerSelectionManual()

      startWorkspaceSession({
        activeSessionIdRef: { current: null },
        owner: { connectionId, profile: 'default' },
        path: '/repos/default-proj',
        requestGateway: vi.fn(),
        startFreshSessionDraft: opts => setNewChatWorkspaceTarget(opts?.workspaceTarget)
      })

      await vi.waitFor(() => {
        expect($activeGatewayProfile.get()).toBe('default')
        expect(getComposerSelectionScope()).toBe(`.registry.${connectionId}.default`)
      })
      expect($currentModel.get()).toBe('')
      expect($currentProvider.get()).toBe('')
      expect(resolveNewChatOwnerRoute()).toEqual({ connectionId, profile: 'default' })
    }
  )

  it('queues behind an in-flight agent switch so a stale activation cannot steal the project draft’s owner', async () => {
    const workGate = deferred<HermesConnection>()
    getConnectionFor.mockImplementation(
      async ({ connectionId, profile }: { connectionId?: string; profile?: string }) => {
        if (profile === 'work') {
          return workGate.promise
        }

        return makeSharedConn(connectionId || 'local', profile || 'default', 'local')
      }
    )

    newSessionInAgent({ connectionId: 'local', profile: 'work' })
    await vi.waitFor(() => expect($gatewaySwapTarget.get()).toBe('work'))

    startWorkspaceSession({
      activeSessionIdRef: { current: null },
      owner: { connectionId: 'local', profile: 'default' },
      path: '/repos/default-proj',
      requestGateway: vi.fn(),
      startFreshSessionDraft: opts => setNewChatWorkspaceTarget(opts?.workspaceTarget)
    })

    workGate.resolve(makeSharedConn('local', 'work', 'local'))

    await vi.waitFor(() => expect($gatewaySwapTarget.get()).toBeNull())
    expect($activeGatewayProfile.get()).toBe('default')
    expect(getComposerSelectionScope()).toBe('.registry.local.default')
    expect(resolveNewChatOwnerRoute()).toEqual({ connectionId: 'local', profile: 'default' })
  })

  it('preserves a legacy bare-key local manual pick for default’s own project while isolating other profiles', async () => {
    const legacyLocal = makeSharedConn('local', 'default', 'local', { registryScoped: false })
    getConnectionFor.mockImplementation(async ({ profile }: { profile?: string }) =>
      profile === 'work' ? makeSharedConn('local', 'work', 'local') : legacyLocal
    )
    setPrimaryGatewayConnection(legacyLocal, 'default')
    setConnection(legacyLocal)
    expect(getComposerSelectionScope()).toBe('')

    setCurrentModel('local-bare-manual')
    setCurrentProvider('anthropic')
    markComposerSelectionManual()

    const sameParams = await desktopSessionCreateParams('/repos/default-proj', {
      connectionId: 'local',
      profile: 'default'
    })
    expect(sameParams).toMatchObject({ model: 'local-bare-manual', provider: 'anthropic' })

    setConnection(legacyLocal)
    const crossParams = await desktopSessionCreateParams('/repos/work-proj', {
      connectionId: 'local',
      profile: 'work'
    })
    expect(crossParams).not.toHaveProperty('model')
    expect(crossParams).not.toHaveProperty('provider')
  })
})
