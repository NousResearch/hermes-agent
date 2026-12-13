import { useStore } from '@nanostores/react'
import { act, cleanup, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import * as sessionsApi from '@/api/sessions'
import * as hermes from '@/hermes'
import { clearSessionDraft, onComposerDraftSyncRequest, stashSessionDraft, takeSessionDraft } from '@/store/composer'
import { $pinnedSessionIds } from '@/store/layout'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $messagingSessions, $sessions } from '@/store/session'
import { setSessionSettled } from '@/store/session-settlement'
import { clearSettlementListAuthority, recordSettlementListAuthority } from '@/store/session-settlement-authority'
import {
  _resetSidebarSnapshotForTests,
  finishSidebarSnapshotRefresh,
  hydrateSidebarSnapshot,
  resetSidebarSnapshotLiveState,
  saveSidebarSnapshot,
  sidebarSnapshotScopeKey
} from '@/store/sidebar-snapshot'
import { makeSessionInfo } from '@/test/session-info'
import type { SessionInfo } from '@/types/hermes'

import { useInactivitySettlement } from './use-inactivity-settlement'

const now = Math.floor(Date.now() / 1000)
const oldRow = (id: string, patch: Partial<SessionInfo> = {}) =>
  makeSessionInfo({
    id,
    title: id,
    profile: 'default',
    connection_id: 'local',
    is_active: false,
    started_at: now - 20 * 86400,
    last_active: now - 20 * 86400,
    message_count: 4,
    ...patch
  })

function liveRows(rows: SessionInfo[]): void {
  $sessions.set(rows)
  recordSettlementListAuthority('recents', { rows, connectionId: $apiRequestScope.get().connectionId })
}

function Sweep() {
  const rows = useStore($sessions)
  useInactivitySettlement(rows)
  return <output>{rows.map(row => `${row.id}:${row.settled_at ? 'settled' : 'active'}`).join(',')}</output>
}

beforeEach(() => {
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  clearSettlementListAuthority()
  $sessions.set([])
  $messagingSessions.set([])
  $pinnedSessionIds.set([])
  clearNotifications()
  vi.spyOn(hermes, 'getHermesConfigRecord').mockResolvedValue({
    sessions: { auto_settle_days: 3, auto_archive: false }
  })
  vi.spyOn(sessionsApi, 'mutateSessionHttp').mockImplementation(
    async (_id, _method, _payload, _owner, _before, revalidate) => {
      await revalidate?.()
      return { ok: true }
    }
  )
})
afterEach(() => {
  cleanup()
  for (const id of ['stored-draft', 'attachment-draft', 'live-editor', 'persisted-draft']) {
    clearSessionDraft(id)
  }
  $sessions.set([])
  clearNotifications()
  $pinnedSessionIds.set([])
  $messagingSessions.set([])
  clearSettlementListAuthority()
  vi.restoreAllMocks()
})

describe('automatic settlement respects human intent', () => {
  it.each(['restore', 'undo'])(
    'keeps a twenty-day-old chat Active after %s and reload without changing activity',
    async action => {
      const original = oldRow('old-chat', { settled_at: now - 10 })
      liveRows([original])
      let view = render(<Sweep />)
      await waitFor(() => expect(hermes.getHermesConfigRecord).toHaveBeenCalled())
      await act(async () => {
        if (action === 'undo') {
          await setSessionSettled(original, true)
          const toast = $notifications.get().find(note => note.action?.label === 'Undo')
          expect(toast).toBeTruthy()
          toast!.action!.onClick()
        } else {
          await setSessionSettled(original, false)
        }
      })
      await waitFor(() => expect($sessions.get()[0].settled_at).toBeNull())
      expect($sessions.get()[0].settlement_active_at).toBeGreaterThanOrEqual(now)
      expect($sessions.get()[0].last_active).toBe(original.last_active)
      const snapshotScope = sidebarSnapshotScopeKey('local', 'default')
      saveSidebarSnapshot(snapshotScope, $sessions.get())
      const writes = vi.mocked(sessionsApi.mutateSessionHttp).mock.calls.length
      const configReads = vi.mocked(hermes.getHermesConfigRecord).mock.calls.length
      view.unmount()
      $sessions.set([])
      _resetSidebarSnapshotForTests()
      expect(hydrateSidebarSnapshot(snapshotScope)).toBe(1)
      expect($sessions.get()[0].settlement_active_at).toBeGreaterThanOrEqual(now)
      view = render(<Sweep />)
      await act(async () => {
        await Promise.resolve()
      })
      expect(hermes.getHermesConfigRecord).toHaveBeenCalledTimes(configReads)
      await act(async () => liveRows([...$sessions.get()]))
      await waitFor(() =>
        expect(vi.mocked(hermes.getHermesConfigRecord).mock.calls.length).toBeGreaterThan(configReads)
      )
      await act(async () => {
        await Promise.resolve()
      })
      expect(screen.getByText('old-chat:active')).toBeTruthy()
      expect(sessionsApi.mutateSessionHttp).toHaveBeenCalledTimes(writes)
      expect($sessions.get()[0].last_active).toBe(original.last_active)
      view.unmount()
    }
  )

  it('keeps pins, fresh drafts, saved text, attachment-only drafts and live editor text visible', async () => {
    $pinnedSessionIds.set(['pending-pin'])
    stashSessionDraft('stored-draft', 'synthetic unsent text', [])
    stashSessionDraft('attachment-draft', '', [{ id: 'attachment', kind: 'file', label: 'synthetic.txt' }])
    stashSessionDraft('persisted-draft', 'synthetic persisted draft', [])
    const stop = onComposerDraftSyncRequest(({ mode, target }) => {
      if (mode === 'flush' && target === 'tile:live-editor') {
        stashSessionDraft('live-editor', 'synthetic fresh keystroke', [])
      }
    })
    liveRows([
      oldRow('pin', { pinned: true }),
      oldRow('pending-pin'),
      oldRow('fresh-draft', { provisional: true }),
      oldRow('stored-draft'),
      oldRow('attachment-draft'),
      oldRow('live-editor'),
      oldRow('persisted-draft')
    ])
    try {
      render(<Sweep />)
      await waitFor(() => expect(hermes.getHermesConfigRecord).toHaveBeenCalled())
      await act(async () => {
        await Promise.resolve()
      })
      expect(sessionsApi.mutateSessionHttp).not.toHaveBeenCalled()
      expect($sessions.get().every(row => !row.settled_at)).toBe(true)
      expect(takeSessionDraft('stored-draft').text).toBe('synthetic unsent text')
      expect(takeSessionDraft('attachment-draft').attachments).toHaveLength(1)
    } finally {
      stop()
    }
  })

  it('rechecks an unsent draft created while the mutation snapshot was loading', async () => {
    const row = oldRow('live-editor')
    liveRows([row])
    vi.mocked(sessionsApi.mutateSessionHttp).mockImplementationOnce(
      async (_id, _method, _payload, _owner, _before, revalidate) => {
        stashSessionDraft('live-editor', 'synthetic draft typed during request', [])
        await revalidate?.()
        return { ok: true }
      }
    )
    await act(async () => {
      expect(await setSessionSettled(row, true, false, true)).toBe(false)
    })
    expect($sessions.get()[0].settled_at ?? null).toBeNull()
    expect(takeSessionDraft('live-editor').text).toBe('synthetic draft typed during request')
  })
})

it('reads configuration once per sweep rather than on sidebar row updates or failed writes', async () => {
  const row = oldRow('retry-cadence')
  liveRows([row])
  vi.mocked(sessionsApi.mutateSessionHttp).mockRejectedValue(new Error('synthetic unavailable owner'))
  function FixedSweep({ rows }: { rows: SessionInfo[] }) {
    useInactivitySettlement(rows)
    return null
  }
  const view = render(<FixedSweep rows={[row]} />)
  await waitFor(() => expect(sessionsApi.mutateSessionHttp).toHaveBeenCalledTimes(1))
  for (let i = 0; i < 5; i++) {
    await act(async () => view.rerender(<FixedSweep rows={[{ ...row, title: `Synthetic update ${i}` }]} />))
  }
  expect(hermes.getHermesConfigRecord).toHaveBeenCalledTimes(1)
  expect(sessionsApi.mutateSessionHttp).toHaveBeenCalledTimes(1)
})

it('discards an old owner config response and never applies it to a colliding foreign row', async () => {
  let release!: (record: Record<string, unknown>) => void
  vi.mocked(hermes.getHermesConfigRecord).mockImplementationOnce(
    () =>
      new Promise(resolve => {
        release = resolve
      })
  )
  liveRows([oldRow('collision')])
  render(<Sweep />)
  await waitFor(() => expect(hermes.getHermesConfigRecord).toHaveBeenCalledTimes(1))
  await act(async () => {
    $apiRequestScope.set({ connectionId: 'synthetic-remote', profile: 'synthetic-profile' })
    $sessions.set([
      oldRow('collision'),
      oldRow('collision', { connection_id: 'synthetic-remote', profile: 'synthetic-profile', pinned: true })
    ])
  })
  await act(async () => release({ sessions: { auto_settle_days: 3, auto_archive: false } }))
  expect(sessionsApi.mutateSessionHttp).not.toHaveBeenCalled()
  expect($sessions.get().every(row => !row.settled_at)).toBe(true)
})

it('retries at most once per minute and sweeps the latest rows', async () => {
  vi.useFakeTimers()
  try {
    const first = oldRow('first-tick')
    liveRows([first])
    vi.mocked(sessionsApi.mutateSessionHttp).mockRejectedValue(new Error('synthetic unavailable owner'))
    function FixedSweep({ rows }: { rows: SessionInfo[] }) {
      useInactivitySettlement(rows)
      return null
    }
    let view!: ReturnType<typeof render>
    await act(async () => {
      view = render(<FixedSweep rows={[first]} />)
    })
    expect(sessionsApi.mutateSessionHttp).toHaveBeenCalledTimes(1)
    const second = oldRow('next-tick')
    await act(async () => {
      liveRows([second])
      view.rerender(<FixedSweep rows={[second]} />)
      await vi.advanceTimersByTimeAsync(59_000)
    })
    expect(sessionsApi.mutateSessionHttp).toHaveBeenCalledTimes(1)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1000)
    })
    expect(hermes.getHermesConfigRecord).toHaveBeenCalledTimes(2)
    expect(sessionsApi.mutateSessionHttp).toHaveBeenCalledTimes(2)
    expect(vi.mocked(sessionsApi.mutateSessionHttp).mock.calls[1][0]).toBe('next-tick')
    view.unmount()
  } finally {
    vi.useRealTimers()
  }
})

it('stops the current sweep after an owner write failure instead of failing every idle chat', async () => {
  liveRows([oldRow('owner-unavailable-a'), oldRow('owner-unavailable-b'), oldRow('owner-unavailable-c')])
  vi.mocked(sessionsApi.mutateSessionHttp).mockRejectedValue(new Error('synthetic unavailable owner'))
  render(<Sweep />)
  await waitFor(() => expect(sessionsApi.mutateSessionHttp).toHaveBeenCalledTimes(1))
  await act(async () => {
    await Promise.resolve()
  })
  expect(sessionsApi.mutateSessionHttp).toHaveBeenCalledTimes(1)
  expect($sessions.get().every(row => !row.settled_at)).toBe(true)
})

it('does not reread disabled configuration after repeated row and equivalent scope renders', async () => {
  vi.mocked(hermes.getHermesConfigRecord).mockResolvedValue({ sessions: { auto_settle_days: 0 } })
  const row = oldRow('disabled-renders')
  liveRows([row])
  render(<Sweep />)
  await waitFor(() => expect(hermes.getHermesConfigRecord).toHaveBeenCalledTimes(1))
  for (let i = 0; i < 12; i++) {
    await act(async () => {
      $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
      $sessions.set([{ ...row, title: `Synthetic disabled update ${i}` }])
    })
  }
  expect(hermes.getHermesConfigRecord).toHaveBeenCalledTimes(1)
  expect(sessionsApi.mutateSessionHttp).not.toHaveBeenCalled()
})

it('does not restart a refused automatic write after its real store rollback', async () => {
  const row = oldRow('store-rollback')
  liveRows([row])
  vi.mocked(sessionsApi.mutateSessionHttp).mockRejectedValue(new Error('synthetic refused patch'))
  render(<Sweep />)
  await waitFor(() => expect(sessionsApi.mutateSessionHttp).toHaveBeenCalledTimes(1))
  for (let i = 0; i < 12; i++) {
    await act(async () => $sessions.set([{ ...$sessions.get()[0], title: `Synthetic refresh ${i}` }]))
  }
  expect($sessions.get()[0].settled_at ?? null).toBeNull()
  expect(vi.mocked(sessionsApi.mutateSessionHttp).mock.calls[0][2]).toEqual({
    settled: true,
    auto_settle_before: row.last_active
  })
  expect(hermes.getHermesConfigRecord).toHaveBeenCalledTimes(1)
  expect(sessionsApi.mutateSessionHttp).toHaveBeenCalledTimes(1)
})

it.each(['fresh-read-result', 'remote-pin'])('revalidates %s arriving during the owner snapshot', async change => {
  const scope = { connectionId: 'synthetic-remote', profile: 'synthetic-profile' }
  $apiRequestScope.set(scope)
  const row = oldRow('owner-snapshot-race', { connection_id: scope.connectionId, profile: scope.profile })
  liveRows([row])
  vi.mocked(sessionsApi.mutateSessionHttp).mockImplementationOnce(
    async (_id, _method, _payload, _owner, _before, revalidate) => {
      if (change === 'fresh-read-result') {
        $sessions.set([{ ...row, last_active: now, unread: false }])
      } else {
        $messagingSessions.set([{ ...row, pinned: true }])
      }
      await revalidate?.()
      return { ok: true }
    }
  )
  await act(async () => expect(await setSessionSettled(row, true, false, true)).toBe(false))
  expect($sessions.get()[0].settled_at ?? null).toBeNull()
  if (change === 'remote-pin') {
    expect($messagingSessions.get()[0].pinned).toBe(true)
  }
})

it.each(['legacy-missing-fields', 'expired-clock', 'recent-clock'])(
  'never sweeps %s cached rows, even after a failed refresh',
  async kind => {
    vi.useFakeTimers()
    try {
      const scope = sidebarSnapshotScopeKey('local', 'default')
      const cached = oldRow(
        'cached-intent',
        kind === 'legacy-missing-fields'
          ? {}
          : {
              settled_at: null,
              settlement_active_at: now - (kind === 'expired-clock' ? 10 * 86400 : 0)
            }
      )
      saveSidebarSnapshot(scope, [cached])
      $sessions.set([])
      _resetSidebarSnapshotForTests()
      expect(hydrateSidebarSnapshot(scope)).toBe(1)
      await act(async () => {
        render(<Sweep />)
        await vi.advanceTimersByTimeAsync(180_000)
      })
      finishSidebarSnapshotRefresh(scope)
      await act(async () => {
        await vi.advanceTimersByTimeAsync(60_000)
      })
      expect(hermes.getHermesConfigRecord).not.toHaveBeenCalled()
      expect(sessionsApi.mutateSessionHttp).not.toHaveBeenCalled()
      // Another client returned this thread while this cache was on disk.
      await act(async () => liveRows([{ ...cached, settled_at: null, settlement_active_at: Date.now() / 1000 }]))
      expect(hermes.getHermesConfigRecord).toHaveBeenCalledTimes(1)
      expect(sessionsApi.mutateSessionHttp).not.toHaveBeenCalled()
      expect($sessions.get()[0].last_active).toBe(cached.last_active)
    } finally {
      vi.useRealTimers()
    }
  }
)

it('sweeps only rows actually returned by a live page, excluding retained stale rows', async () => {
  const stale = oldRow('retained-cache')
  const fresh = oldRow('live-eligible')
  $sessions.set([stale, fresh])
  recordSettlementListAuthority('recents', { rows: [fresh], connectionId: 'local' })
  render(<Sweep />)
  await waitFor(() => expect(sessionsApi.mutateSessionHttp).toHaveBeenCalledTimes(1))
  expect(vi.mocked(sessionsApi.mutateSessionHttp).mock.calls[0][0]).toBe(fresh.id)
  expect($sessions.get().find(row => row.id === stale.id)!.settled_at ?? null).toBeNull()
})

it('cancels automatic eligibility when live authority is reset during snapshot loading', async () => {
  const row = oldRow('authority-reset')
  liveRows([row])
  vi.mocked(sessionsApi.mutateSessionHttp).mockImplementationOnce(
    async (_id, _method, _body, _owner, _before, revalidate) => {
      resetSidebarSnapshotLiveState()
      await revalidate?.()
      return { ok: true }
    }
  )
  await act(async () => expect(await setSessionSettled(row, true, false, true)).toBe(false))
  expect($sessions.get()[0].settled_at ?? null).toBeNull()
})

it.each([
  '409: {"detail":"session_busy"}',
  'Error invoking remote method \'hermes:api\': Error: 409: {"detail":"session_busy"}',
  '409: {"detail":"revision_conflict"}'
])('keeps manual Undo visible and continues past expected automatic refusal %s', async message => {
  const first = oldRow('conflicted-first')
  const later = oldRow('eligible-later')
  const manual = oldRow('manual-undo', { last_active: now })
  liveRows([first, later, manual])
  await act(async () => {
    expect(await setSessionSettled(manual, true)).toBe(true)
  })
  const undo = $notifications.get().find(note => note.action?.label === 'Undo')!
  expect(undo).toBeTruthy()
  vi.mocked(sessionsApi.mutateSessionHttp).mockClear()
  vi.mocked(sessionsApi.mutateSessionHttp).mockRejectedValueOnce(new Error(message))
  render(<Sweep />)
  await waitFor(() => expect(sessionsApi.mutateSessionHttp).toHaveBeenCalledTimes(2))
  expect(vi.mocked(sessionsApi.mutateSessionHttp).mock.calls.map(call => call[0])).toEqual([first.id, later.id])
  expect($sessions.get().find(row => row.id === first.id)!.settled_at ?? null).toBeNull()
  expect($sessions.get().find(row => row.id === later.id)!.settled_at).toBeGreaterThan(0)
  expect($notifications.get()[0]).toBe(undo)
  expect($notifications.get().some(note => note.kind === 'error')).toBe(false)
  await act(async () => {
    undo.action!.onClick()
  })
  await waitFor(() => expect($sessions.get().find(row => row.id === manual.id)!.settled_at).toBeNull())
})

it('quiet automatic refusal preserves newer remote state and never signals an outage', async () => {
  const row = oldRow('quiet-rollback')
  liveRows([row])
  const remote = { ...row, settled_at: null, pinned: true, unread: true }
  const onOutage = vi.fn()
  vi.mocked(sessionsApi.mutateSessionHttp).mockImplementationOnce(async () => {
    $sessions.set([remote])
    throw new Error('Error invoking remote method \'hermes:api\': Error: 409: {"detail":"session_busy"}')
  })
  await act(async () => expect(await setSessionSettled(row, true, false, true, onOutage)).toBe(false))
  expect($sessions.get()[0]).toBe(remote)
  expect(onOutage).not.toHaveBeenCalled()
  expect($notifications.get()).toHaveLength(0)
})

it.each(['503: {"detail":"session_busy"}', 'network timeout while contacting owner'])(
  'still stops and reports a real automatic outage: %s',
  async message => {
    liveRows([oldRow('outage-first'), oldRow('outage-later')])
    vi.mocked(sessionsApi.mutateSessionHttp).mockRejectedValue(new Error(message))
    render(<Sweep />)
    await waitFor(() => expect(sessionsApi.mutateSessionHttp).toHaveBeenCalledTimes(1))
    await act(async () => {
      await Promise.resolve()
    })
    expect(sessionsApi.mutateSessionHttp).toHaveBeenCalledTimes(1)
    expect($notifications.get().filter(note => note.kind === 'error')).toHaveLength(1)
    expect($sessions.get().every(row => !row.settled_at)).toBe(true)
  }
)
