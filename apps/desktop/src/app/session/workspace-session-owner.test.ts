import { afterEach, describe, expect, it, vi } from 'vitest'

import { $newChatProfile, $newChatRoute, resolveNewChatOwnerRoute } from '@/store/profile'
import {
  $currentBranch,
  $newChatWorkspaceTarget,
  rotateFreshDraftKey,
  setCurrentBranch,
  setNewChatWorkspaceTarget
} from '@/store/session'

import { startWorkspaceSession } from './workspace-session-target'

const { ensureGatewayAgent, requestGatewayForAgent } = vi.hoisted(() => ({
  ensureGatewayAgent: vi.fn(async (_connectionId: string, _profile: string, _options: { signal?: AbortSignal }) => {}),
  requestGatewayForAgent: vi.fn()
}))

vi.mock('@/store/profile', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  ensureGatewayAgent
}))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  requestGatewayForAgent
}))

describe('startWorkspaceSession for a project another gateway owns', () => {
  afterEach(() => {
    setCurrentBranch('')
    setNewChatWorkspaceTarget(undefined)
    $newChatRoute.set(null)
    $newChatProfile.set(null)
    vi.clearAllMocks()
  })

  it('creates the draft on the owner and resolves the folder there, not on the window gateway', async () => {
    requestGatewayForAgent.mockResolvedValue({ branch: 'feature', cwd: '/code/app' })
    const requestGateway = vi.fn()
    const followActiveSessionCwd = vi.fn()
    const onExplicitWorkspace = vi.fn()

    startWorkspaceSession({
      activeSessionIdRef: { current: null },
      followActiveSessionCwd,
      onExplicitWorkspace,
      owner: { connectionId: 'studio', profile: 'research' },
      path: '/code/app',
      requestGateway,
      startFreshSessionDraft: options => setNewChatWorkspaceTarget(options?.workspaceTarget)
    })

    await vi.waitFor(() => expect($currentBranch.get()).toBe('feature'))

    expect(resolveNewChatOwnerRoute()).toEqual({ connectionId: 'studio', profile: 'research' })
    expect($newChatWorkspaceTarget.get()).toBe('/code/app')
    expect(ensureGatewayAgent).toHaveBeenCalledWith(
      'studio',
      'research',
      expect.objectContaining({ signal: expect.any(AbortSignal) })
    )
    expect(requestGatewayForAgent).toHaveBeenCalledWith('studio', 'research', 'config.get', {
      key: 'project',
      cwd: '/code/app',
      profile: 'research'
    })
    // The window's own gateway and project tree have a different (or no) project at this path.
    expect(requestGateway).not.toHaveBeenCalled()
    expect(followActiveSessionCwd).not.toHaveBeenCalled()
    expect(onExplicitWorkspace).not.toHaveBeenCalled()
  })

  it('cancels a pending project activation when a newer draft replaces it', async () => {
    let finish: () => void = () => undefined
    ensureGatewayAgent.mockImplementationOnce(
      () =>
        new Promise<void>(resolve => {
          finish = resolve
        })
    )
    requestGatewayForAgent.mockResolvedValue({})

    startWorkspaceSession({
      activeSessionIdRef: { current: null },
      owner: { connectionId: 'studio', profile: 'research' },
      path: '/code/app',
      requestGateway: vi.fn(),
      startFreshSessionDraft: options => setNewChatWorkspaceTarget(options?.workspaceTarget)
    })

    const signal = ensureGatewayAgent.mock.calls[0]?.[2].signal
    expect(signal?.aborted).toBe(false)
    rotateFreshDraftKey()
    expect(signal?.aborted).toBe(true)
    finish()
  })
})
