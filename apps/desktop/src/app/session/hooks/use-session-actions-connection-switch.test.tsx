import { act, cleanup, render, waitFor } from '@testing-library/react'
import type { MutableRefObject } from 'react'
import { useEffect } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $freshDraftReady, $selectedStoredSessionId, setSelectedStoredSessionId } from '@/store/session'

import type { ClientSessionState } from '../../types'

import { useSessionActions } from './use-session-actions'

vi.mock('@/components/pane-shell/tree/store', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  noteActiveTreeGroup: vi.fn(),
  revealTreePane: vi.fn()
}))

type StartFreshSessionDraft = ReturnType<typeof useSessionActions>['startFreshSessionDraft']

function DraftHarness({
  onFreshDraftRouteIntent,
  onReady,
  routedId
}: {
  onFreshDraftRouteIntent?: () => void
  onReady: (start: StartFreshSessionDraft) => void
  routedId: null | string
}) {
  const ref = <T,>(value: T): MutableRefObject<T> => ({ current: value })

  const actions = useSessionActions({
    activeSessionId: null,
    activeSessionIdRef: ref<string | null>(null),
    busyRef: ref(false),
    creatingSessionRef: ref(false),
    ensureSessionState: () => ({}) as ClientSessionState,
    getRouteToken: () => 'token',
    getRoutedStoredSessionId: () => routedId,
    navigate: vi.fn() as never,
    onFreshDraftRouteIntent,
    requestGateway: vi.fn(async () => ({}) as never),
    resetViewSync: vi.fn(),
    routedSessionId: null,
    runtimeIdByStoredSessionIdRef: ref(new Map<string, string>()),
    selectedStoredSessionId: null,
    selectedStoredSessionIdRef: ref<string | null>(null),
    sessionStateByRuntimeIdRef: ref(new Map<string, ClientSessionState>()),
    syncSessionStateToView: vi.fn(),
    updateSessionState: () => ({}) as ClientSessionState
  })

  useEffect(() => {
    onReady(actions.startFreshSessionDraft)
  }, [actions, onReady])

  return null
}

describe('startFreshSessionDraft across a connection change', () => {
  afterEach(() => {
    cleanup()
    setSelectedStoredSessionId(null)
  })

  it('keeps a chat the preserved address names as that chat, not a blank draft (#174092)', async () => {
    // A connection apply while a chat is open preserves the address. A ready
    // blank draft under a chat's address is a spinner nothing resolves; the
    // chat must stay un-bound so route resume reopens it. An overlay address
    // (no chat) still gets the blank draft.
    for (const [routed, ready] of [
      ['stored-open-chat', false],
      [null, true]
    ] as const) {
      let start: StartFreshSessionDraft | null = null
      const onFreshDraftRouteIntent = vi.fn()
      setSelectedStoredSessionId('stored-open-chat')
      render(
        <DraftHarness
          onFreshDraftRouteIntent={onFreshDraftRouteIntent}
          onReady={value => (start = value)}
          routedId={routed}
        />
      )
      await waitFor(() => expect(start).not.toBeNull())

      act(() => start!({ preserveRoute: true, workspaceTarget: null }))

      expect($selectedStoredSessionId.get()).toBeNull()
      expect($freshDraftReady.get()).toBe(ready)
      // The routed-chat intent survives only when the address names a chat.
      expect(onFreshDraftRouteIntent).toHaveBeenCalledTimes(routed ? 0 : 1)
      cleanup()
    }
  })
})
