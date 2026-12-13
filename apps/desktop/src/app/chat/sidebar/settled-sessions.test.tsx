import { useStore } from '@nanostores/react'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import * as sessionsApi from '@/api/sessions'
import * as hermes from '@/hermes'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $sessions } from '@/store/session'
import { setSessionSettled } from '@/store/session-settlement'
import { clearSettlementListAuthority, recordSettlementListAuthority } from '@/store/session-settlement-authority'
import { isSessionSettled } from '@/store/session-settlement-policy'
import { $sessionStates, $sessionTiles } from '@/store/session-states'
import { makeSessionInfo } from '@/test/session-info'

import { SessionSettlementControl } from './session-settlement-control'
import { SettledSessions } from './settled-sessions'

const resume = vi.fn()
function Journey({ query = '' }: { query?: string }) {
  const rows = useStore($sessions)
  return (
    <>
      <div aria-label="Active">
        {rows
          .filter(row => !isSessionSettled(row, 'idle'))
          .map(row => (
            <div key={row.id}>
              {row.title}
              <SessionSettlementControl row={row} />
            </div>
          ))}
      </div>
      <SettledSessions onResumeSession={resume} query={query} rows={rows} />
    </>
  )
}

beforeEach(() => {
  resume.mockReset()
  clearNotifications()
  $sessions.set([])
  $sessionStates.set({})
  $sessionTiles.set([])
  clearSettlementListAuthority()
  vi.spyOn(sessionsApi, 'mutateSessionHttp').mockResolvedValue({ ok: true })
})
afterEach(() => {
  cleanup()
  clearSettlementListAuthority()
  $sessionStates.set({})
  $sessionTiles.set([])
  vi.restoreAllMocks()
  $sessions.set([])
  clearNotifications()
})

describe('Settled history', () => {
  it('folds handled work, reads and searches without waking, then explicitly restores and undoes', async () => {
    const row = makeSessionInfo({
      id: 'synthetic',
      title: 'Synthetic handled work',
      is_active: false,
      connection_id: 'local',
      profile: 'default'
    })
    $sessions.set([row])
    const view = render(<Journey />)
    fireEvent.click(screen.getByRole('button', { name: 'Settle' }))
    await waitFor(() => expect(screen.getByText('Settled (1)')).toBeTruthy())
    expect((screen.getByText('Settled (1)').closest('details') as HTMLDetailsElement).open).toBe(false)
    expect($sessions.get()[0].pinned).toBe(row.pinned)
    expect(sessionsApi.mutateSessionHttp).toHaveBeenCalledWith(
      'synthetic',
      'PATCH',
      { settled: true },
      expect.objectContaining({ connectionId: 'local', profile: 'default' })
    )
    view.rerender(<Journey query="handled" />)
    fireEvent.click(screen.getByRole('button', { name: 'Synthetic handled work' }))
    expect(resume).toHaveBeenCalledWith('synthetic', expect.objectContaining({ settled_at: expect.any(Number) }))
    expect(sessionsApi.mutateSessionHttp).toHaveBeenCalledTimes(1)
    fireEvent.click(screen.getByRole('button', { name: 'Return to Active' }))
    await waitFor(() => expect($sessions.get()[0].settled_at).toBeNull())
    await act(async () => {
      await setSessionSettled($sessions.get()[0], true)
    })
    const toast = $notifications.get().find(note => note.action?.label === 'Undo')
    await act(async () => {
      toast?.action?.onClick()
    })
    expect($sessions.get()[0].settled_at).toBeNull()
  })

  it('rolls back a refused write without changing archive or pin state', async () => {
    const row = makeSessionInfo({
      id: 'failed',
      title: 'Synthetic failure',
      archived: false,
      pinned: true,
      is_active: false
    })
    $sessions.set([row])
    vi.mocked(sessionsApi.mutateSessionHttp).mockRejectedValueOnce(new Error('revision_conflict'))
    await act(async () => {
      expect(await setSessionSettled(row, true)).toBe(false)
    })
    expect($sessions.get()[0]).toMatchObject({ archived: false, pinned: true })
    expect($sessions.get()[0].settled_at ?? null).toBeNull()
    expect($notifications.get().some(note => note.kind === 'error')).toBe(true)
  })
})

it('a late refusal cannot restore an older receipt over new remote attention', async () => {
  const row = makeSessionInfo({ id: 'remote-race', settled_at: 100, is_active: false })
  $sessions.set([row])
  let reject!: (reason: Error) => void
  vi.mocked(sessionsApi.mutateSessionHttp).mockImplementationOnce(
    () =>
      new Promise((_resolve, rejectPromise) => {
        reject = rejectPromise
      })
  )
  const action = setSessionSettled(row, false)
  $sessions.set([{ ...row, settled_at: null, unread: true }])
  reject(new Error('revision_conflict'))
  await act(async () => {
    await action
  })
  expect($sessions.get()[0]).toMatchObject({ settled_at: null, unread: true })
})

it('does not retry a refused attention wake on every row refresh, but permits explicit recovery', async () => {
  const row = makeSessionInfo({
    id: 'wake-refusal',
    settled_at: 100,
    unread: true,
    is_active: false,
    connection_id: 'local',
    profile: 'default'
  })
  $sessions.set([row])
  vi.mocked(sessionsApi.mutateSessionHttp).mockRejectedValue(new Error('synthetic unavailable owner'))
  const retryView = (rows: (typeof row)[]) => (
    <>
      <SettledSessions onResumeSession={resume} rows={rows} />
      <SessionSettlementControl row={row} />
    </>
  )
  const view = render(retryView([row]))
  await waitFor(() => expect(sessionsApi.mutateSessionHttp).toHaveBeenCalledTimes(1))
  for (let i = 0; i < 5; i++) {
    await act(async () => view.rerender(retryView([{ ...row }])))
  }
  expect(sessionsApi.mutateSessionHttp).toHaveBeenCalledTimes(1)
  vi.mocked(sessionsApi.mutateSessionHttp).mockResolvedValue({ ok: true })
  await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Return to Active' })))
  expect(sessionsApi.mutateSessionHttp).toHaveBeenCalledTimes(2)
  expect($sessions.get()[0].settled_at).toBeNull()
})

it('keeps the receipt through optimistic busy and a failed send, then wakes for confirmed work', async () => {
  const owner = { connectionId: 'local', profile: 'default' }
  const row = makeSessionInfo({
    id: 'refused-send',
    settled_at: 100,
    is_active: false,
    connection_id: owner.connectionId,
    profile: owner.profile
  })
  $sessions.set([row])
  const state = {
    ...createClientSessionState(),
    storedSessionId: row.id,
    owner,
    busy: true,
    awaitingResponse: true,
    turnLive: false
  }
  $sessionStates.set({ runtime: state })
  render(<SettledSessions onResumeSession={resume} rows={[row]} />)
  await act(async () => {
    await Promise.resolve()
  })
  expect(sessionsApi.mutateSessionHttp).not.toHaveBeenCalled()
  await act(async () =>
    $sessionStates.set({
      runtime: {
        ...state,
        busy: false,
        awaitingResponse: false,
        messages: [{ id: 'failure', role: 'assistant', parts: [], error: 'Synthetic refused send', failedSend: true }]
      }
    })
  )
  expect(sessionsApi.mutateSessionHttp).not.toHaveBeenCalled()
  expect($sessions.get()[0].settled_at).toBe(100)
  await act(async () => $sessionStates.set({ runtime: { ...state, turnLive: true } }))
  await waitFor(() => expect(sessionsApi.mutateSessionHttp).toHaveBeenCalledTimes(1))
  expect($sessions.get()[0].settled_at).toBeNull()
})

it('wakes for an owned error while protecting a colliding row on another owner', async () => {
  const row = makeSessionInfo({
    id: 'same-id',
    settled_at: 100,
    is_active: false,
    connection_id: 'synthetic-remote',
    profile: 'synthetic-profile'
  })
  const local = { ...row, connection_id: 'local', profile: 'default' }
  $sessions.set([local, row])
  $sessionStates.set({
    runtime: {
      ...createClientSessionState(),
      storedSessionId: row.id,
      owner: { connectionId: row.connection_id!, profile: row.profile! },
      messages: [{ id: 'error', role: 'assistant', parts: [], error: 'Synthetic failed turn', timestamp: 101 }]
    }
  })
  render(<SettledSessions onResumeSession={resume} rows={[local, row]} />)
  await waitFor(() => expect(sessionsApi.mutateSessionHttp).toHaveBeenCalledTimes(1))
  expect(sessionsApi.mutateSessionHttp).toHaveBeenCalledWith(
    row.id,
    'PATCH',
    { settled: false },
    { connectionId: 'synthetic-remote', profile: 'synthetic-profile' }
  )
  expect($sessions.get().find(candidate => candidate.connection_id === 'local')!.settled_at).toBe(100)
  expect(screen.getByText('Settled (1)')).toBeTruthy()
  expect($sessions.get().find(candidate => candidate.connection_id === 'synthetic-remote')!.settled_at).toBeNull()
})

it('does not replay an old runtime error as new attention after a metadata refresh', async () => {
  const row = makeSessionInfo({
    id: 'old-error',
    settled_at: 200,
    is_active: false,
    connection_id: 'local',
    profile: 'default'
  })
  $sessions.set([row])
  $sessionStates.set({
    runtime: {
      ...createClientSessionState(),
      storedSessionId: row.id,
      owner: { connectionId: 'local', profile: 'default' },
      messages: [{ id: 'error', role: 'assistant', parts: [], error: 'Synthetic previous failure', timestamp: 100 }]
    }
  })
  const view = render(<SettledSessions onResumeSession={resume} rows={[row]} />)
  await act(async () =>
    view.rerender(<SettledSessions onResumeSession={resume} rows={[{ ...row, title: 'Synthetic renamed error' }]} />)
  )
  expect(sessionsApi.mutateSessionHttp).not.toHaveBeenCalled()
  expect($sessions.get()[0].settled_at).toBe(200)
})

it('persists attention that arrives while an automatic settle is awaiting its reply', async () => {
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  vi.spyOn(hermes, 'getHermesConfigRecord').mockResolvedValue({ sessions: { auto_settle_days: 0 } })
  const row = makeSessionInfo({
    id: 'pending-settle-attention',
    connection_id: 'local',
    profile: 'default',
    is_active: false,
    last_active: 100,
    started_at: 100,
    message_count: 4
  })
  $sessions.set([row])
  recordSettlementListAuthority('recents', { rows: [row], connectionId: 'local' })
  let acknowledge!: () => void
  vi.mocked(sessionsApi.mutateSessionHttp).mockImplementationOnce(
    async (_id, _method, _body, _owner, _before, revalidate) => {
      await revalidate?.()
      await new Promise<void>(resolve => {
        acknowledge = resolve
      })
      return { ok: true }
    }
  )
  render(<Journey />)
  let action!: Promise<boolean>
  await act(async () => {
    action = setSessionSettled(row, true, false, true)
  })
  expect(sessionsApi.mutateSessionHttp).toHaveBeenCalledTimes(1)
  await act(async () => $sessions.set([{ ...$sessions.get()[0], unread: true }]))
  expect(sessionsApi.mutateSessionHttp).toHaveBeenCalledTimes(1)
  await act(async () => {
    acknowledge()
    await action
  })
  await waitFor(() => expect(sessionsApi.mutateSessionHttp).toHaveBeenCalledTimes(2))
  expect(vi.mocked(sessionsApi.mutateSessionHttp).mock.calls[1][2]).toEqual({ settled: false })
  expect($sessions.get()[0].settled_at).toBeNull()
})

it('quietly bounds an expected background wake conflict while explicit recovery still reports refusal', async () => {
  const row = makeSessionInfo({
    id: 'quiet-wake',
    settled_at: 100,
    unread: true,
    is_active: false,
    connection_id: 'local',
    profile: 'default'
  })
  $sessions.set([row])
  vi.mocked(sessionsApi.mutateSessionHttp).mockRejectedValue(new Error('409: {"detail":"session_busy"}'))
  render(<Journey />)
  await waitFor(() => expect(sessionsApi.mutateSessionHttp).toHaveBeenCalledTimes(1))
  for (let i = 0; i < 5; i++) {
    await act(async () => $sessions.set([{ ...$sessions.get()[0] }]))
  }
  expect(sessionsApi.mutateSessionHttp).toHaveBeenCalledTimes(1)
  expect($notifications.get().some(note => note.kind === 'error')).toBe(false)
  expect($sessions.get()[0]).toMatchObject({ settled_at: 100, unread: true })
  await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Return to Active' })))
  expect(sessionsApi.mutateSessionHttp).toHaveBeenCalledTimes(2)
  expect($notifications.get().filter(note => note.kind === 'error')).toHaveLength(1)
})
