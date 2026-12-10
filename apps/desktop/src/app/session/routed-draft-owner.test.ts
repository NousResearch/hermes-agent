import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  $committedDraftOwner,
  _resetDraftUrlSyncForTests,
  beginPendingDraftPick,
  clearPendingDraftPick,
  noteCommittedDraftOwner
} from '@/store/draft-url-sync'
import type * as ProfileStore from '@/store/profile'
import {
  $activeSessionId,
  $selectedStoredSessionId,
  rotateFreshDraftKey,
  setActiveSessionId,
  setSelectedStoredSessionId
} from '@/store/session'
import { deferred } from '@/test/deferred'

const ensureGatewayAgent = vi.hoisted(() => vi.fn())
const notifyError = vi.hoisted(() => vi.fn())

vi.mock('@/store/profile', async importOriginal => ({
  ...(await importOriginal<typeof ProfileStore>()),
  ensureGatewayAgent: (...args: unknown[]) => ensureGatewayAgent(...args)
}))

vi.mock('@/store/notifications', () => ({
  notifyError: (...args: unknown[]) => notifyError(...args)
}))

import { currentNewChatIntent, invalidateNewChatIntent, pinNewChatProfile, pinNewChatRoute } from '@/store/profile'
import { $profileSwitchFailure, $profileSwitchPending } from '@/store/profile-switch-state'

import { adoptRoutedNewChatOwner, isRoutedDraftSupersededByPick } from './routed-draft-owner'

beforeEach(() => {
  _resetDraftUrlSyncForTests()
  ensureGatewayAgent.mockReset()
  notifyError.mockReset()
  $profileSwitchFailure.set(null)
  $profileSwitchPending.set(null)
  setSelectedStoredSessionId(null)
  setActiveSessionId(null)
})

afterEach(() => {
  _resetDraftUrlSyncForTests()
  $profileSwitchFailure.set(null)
  $profileSwitchPending.set(null)
  setSelectedStoredSessionId(null)
  setActiveSessionId(null)
})

describe('adoptRoutedNewChatOwner', () => {
  it('aborts an in-flight cold draft dial when a newer draft replaces it without selecting a session', async () => {
    const dial = deferred<void>()
    let capturedSignal: AbortSignal | undefined

    ensureGatewayAgent.mockImplementationOnce(
      async (_conn: string, _profile: string, options?: { beforeActivate?: () => boolean; signal?: AbortSignal }) => {
        expect(options?.beforeActivate?.()).toBe(true)
        capturedSignal = options?.signal
        await dial.promise
      }
    )

    adoptRoutedNewChatOwner({ connectionId: 'hosted', profile: 'Reviewer' })
    expect(capturedSignal?.aborted).toBe(false)

    rotateFreshDraftKey()
    expect(capturedSignal?.aborted).toBe(true)

    dial.resolve()
    await Promise.resolve()
    await Promise.resolve()

    expect($committedDraftOwner.get()).toBeNull()
    expect(notifyError).not.toHaveBeenCalled()
  })

  it('aborts an in-flight dial immediately when another agent or profile intent is pinned', async () => {
    const firstDial = deferred<void>()
    let firstSignal: AbortSignal | undefined
    ensureGatewayAgent.mockImplementationOnce(
      async (_conn: string, _profile: string, options?: { signal?: AbortSignal }) => {
        firstSignal = options?.signal
        await firstDial.promise
      }
    )

    adoptRoutedNewChatOwner({ connectionId: 'hosted', profile: 'Reviewer' })
    expect(firstSignal?.aborted).toBe(false)

    pinNewChatRoute({ connectionId: 'local', profile: 'work' })
    expect(firstSignal?.aborted).toBe(true)

    firstDial.resolve()
    await Promise.resolve()

    const secondDial = deferred<void>()
    let secondSignal: AbortSignal | undefined
    ensureGatewayAgent.mockImplementationOnce(
      async (_conn: string, _profile: string, options?: { signal?: AbortSignal }) => {
        secondSignal = options?.signal
        await secondDial.promise
      }
    )

    adoptRoutedNewChatOwner({ connectionId: 'hosted', profile: 'ReviewerMain' })
    expect(secondSignal?.aborted).toBe(false)

    pinNewChatProfile('notes')
    expect(secondSignal?.aborted).toBe(true)

    secondDial.resolve()
    await Promise.resolve()
  })

  it('records a committed local draft owner when the routed adoption finishes uncontested', async () => {
    ensureGatewayAgent.mockResolvedValueOnce(undefined)

    adoptRoutedNewChatOwner({ connectionId: 'local', profile: 'work' })
    await Promise.resolve()
    await Promise.resolve()

    expect($committedDraftOwner.get()?.route).toEqual({ connectionId: 'local', profile: 'work' })
    expect(notifyError).not.toHaveBeenCalled()
    expect($selectedStoredSessionId.get()).toBeNull()
    expect($activeSessionId.get()).toBeNull()
  })

  it('marks preserved remote draft owners superseded while a newer pick is pending or committed on the current intent', () => {
    const ownerA = { connectionId: 'hosted-a', profile: 'alpha' }
    const ownerB = { connectionId: 'hosted-b', profile: 'beta' }

    expect(isRoutedDraftSupersededByPick(ownerA)).toBe(false)

    pinNewChatRoute(ownerB)
    const intentB = currentNewChatIntent()
    beginPendingDraftPick(intentB)
    expect(isRoutedDraftSupersededByPick(ownerA)).toBe(true)

    // After B commits and clears pending, stale A in the same commit is still superseded while B itself is not.
    noteCommittedDraftOwner(ownerB, intentB)
    clearPendingDraftPick(intentB)
    expect(isRoutedDraftSupersededByPick(ownerA)).toBe(true)
    expect(isRoutedDraftSupersededByPick(ownerB)).toBe(false)

    // A later failed pick that clears pending without committing leaves A eligible again.
    pinNewChatRoute({ connectionId: 'offline', profile: 'gamma' })
    const intentC = currentNewChatIntent()
    beginPendingDraftPick(intentC)
    expect(isRoutedDraftSupersededByPick(ownerA)).toBe(true)
    clearPendingDraftPick(intentC)
    expect(isRoutedDraftSupersededByPick(ownerA)).toBe(false)
  })

  it('preserves pick intent and Retry failure state during recovery adoption and aborts if Retry starts', async () => {
    const dial = deferred<void>()
    let capturedOptions: { preserveFailureRetry?: boolean; signal?: AbortSignal } | undefined
    ensureGatewayAgent.mockImplementationOnce(
      async (_conn: string, _profile: string, options?: { preserveFailureRetry?: boolean; signal?: AbortSignal }) => {
        capturedOptions = options
        await dial.promise
      }
    )

    const retry = vi.fn()
    const intentBefore = currentNewChatIntent()
    $profileSwitchFailure.set({ profile: 'beta', retry })

    adoptRoutedNewChatOwner({ connectionId: 'hosted-a', profile: 'alpha' }, { preserveFailureRetry: true })
    expect(currentNewChatIntent()).toBe(intentBefore)
    expect($profileSwitchFailure.get()?.profile).toBe('beta')
    expect(capturedOptions?.preserveFailureRetry).toBe(true)
    expect(capturedOptions?.signal?.aborted).toBe(false)

    // Starting a Retry immediately aborts recovery without emitting an error toast.
    $profileSwitchPending.set('beta')
    expect(capturedOptions?.signal?.aborted).toBe(true)

    dial.resolve()
    await Promise.resolve()
    await Promise.resolve()

    expect($committedDraftOwner.get()).toBeNull()
    expect(notifyError).not.toHaveBeenCalled()
  })

  it('aborts an in-flight routed adoption when invalidateNewChatIntent fires (e.g. Back to bare /#/)', async () => {
    const dial = deferred<void>()
    let capturedSignal: AbortSignal | undefined
    ensureGatewayAgent.mockImplementationOnce(
      async (_conn: string, _profile: string, options?: { signal?: AbortSignal }) => {
        capturedSignal = options?.signal
        await dial.promise
      }
    )

    adoptRoutedNewChatOwner({ connectionId: 'hosted-a', profile: 'alpha' })
    expect(capturedSignal?.aborted).toBe(false)

    invalidateNewChatIntent()
    expect(capturedSignal?.aborted).toBe(true)

    dial.resolve()
    await Promise.resolve()
    await Promise.resolve()

    expect($committedDraftOwner.get()).toBeNull()
    expect(notifyError).not.toHaveBeenCalled()
  })
})
