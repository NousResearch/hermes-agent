// Archiving the chat main holds, from a page in front of it (the Inbox), must not open a new chat over that page.
import { act, cleanup, render, waitFor } from '@testing-library/react'
import type { MutableRefObject } from 'react'
import { useEffect } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { $workspaceIsPage } from '@/app/routes'
import { type SessionInfo, setSessionArchived } from '@/hermes'

import type { ClientSessionState } from '../../../types'

import { useSessionActions } from './index'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  setApiRequestProfile: vi.fn(),
  setSessionArchived: vi.fn()
}))

type Archive = ReturnType<typeof useSessionActions>['archiveSession']

const ref = <T,>(value: T): MutableRefObject<T> => ({ current: value })
const selected = ref<null | string>(null)
const navigate = vi.fn()

function Harness({ onReady }: { onReady: (archive: Archive) => void }) {
  const { archiveSession } = useSessionActions({
    activeSessionId: null,
    activeSessionIdRef: ref<string | null>(null),
    busyRef: ref(false),
    creatingSessionRef: ref(false),
    ensureSessionState: () => ({}) as ClientSessionState,
    getRouteToken: () => 'token',
    getRoutedStoredSessionId: () => null,
    navigate: navigate as never,
    requestGateway: vi.fn().mockResolvedValue(undefined),
    resetViewSync: vi.fn(),
    routedSessionId: null,
    runtimeIdByStoredSessionIdRef: ref(new Map<string, string>()),
    selectedStoredSessionId: null,
    selectedStoredSessionIdRef: selected,
    sessionStateByRuntimeIdRef: ref(new Map<string, ClientSessionState>()),
    syncSessionStateToView: vi.fn(),
    updateSessionState: () => ({}) as ClientSessionState
  })

  useEffect(() => onReady(archiveSession), [archiveSession, onReady])

  return null
}

afterEach(() => {
  cleanup()
  $workspaceIsPage.set(false)
})

it.each([
  ['a page is in front', true, 0],
  ['the chat itself is in front', false, 1]
])('archives the open chat when %s', async (_, page, opened) => {
  vi.mocked(setSessionArchived).mockResolvedValue({ ok: true })
  navigate.mockClear()
  selected.current = 'run'
  $workspaceIsPage.set(page)
  let archive: Archive | undefined
  render(<Harness onReady={next => (archive = next)} />)
  await waitFor(() => expect(archive).toBeDefined())

  await act(() => archive!('run', { id: 'run', profile: 'default', source: 'cron' } as SessionInfo))

  expect(setSessionArchived).toHaveBeenCalledWith('run', true, 'default')
  expect(selected.current).toBeNull()
  expect(navigate).toHaveBeenCalledTimes(opened)
})
