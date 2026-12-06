import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { HermesApiRequest, HermesConnection } from '@/global'
import { _resetCoveredSessionRowsForTests } from '@/store/covered-session-rows'
import {
  $cronSessions,
  $messagingSessions,
  $sessions,
  setConnection,
  setCronSessions,
  setMessagingSessions,
  setSessions
} from '@/store/session'
import { tombstoneSessions, untombstoneSessions } from '@/store/session-removal'
import { _resetSidebarSnapshotForTests } from '@/store/sidebar-snapshot'
import { makeSessionInfo } from '@/test/session-info'

import { dropListedSession } from './use-session-actions/utils'
import { useSessionListActions } from './use-session-list-actions'

// A device whose gateway did not answer (not connected, or its read failed) keeps its chats in the
// sidebar until an answer covers it. Answers are supplied at the request boundary, the way the
// native main process returns them; the hook, the request builders and the stores are real.

type Win = Window & { hermesDesktop?: Window['hermesDesktop'] }

const row = (id: string, connection_id: string | undefined, source = 'desktop') =>
  makeSessionInfo({ connection_id, id, last_active: 1000, message_count: 2, profile: 'default', source, title: id })

let answer: { cron?: ReturnType<typeof row>[]; rows: ReturnType<typeof row>[]; uncovered?: string[] }
const requests: string[] = []

beforeEach(() => {
  requests.length = 0
  setSessions([])
  setCronSessions([])
  setMessagingSessions([])
  ;(window as Win).hermesDesktop = {
    api: vi.fn(async (request: HermesApiRequest) => {
      requests.push(request.path)
      const pick = (messaging: boolean) => answer.rows.filter(r => (r.source === 'telegram') === messaging)
      const uncovered = answer.uncovered ? { uncovered_connections: answer.uncovered } : {}

      if (request.path.startsWith('/api/profiles/sessions/sidebar')) {
        return {
          cron: { sessions: answer.cron ?? [], ...uncovered },
          messaging: { sessions: pick(true), ...uncovered },
          recents: { sessions: pick(false), ...uncovered }
        }
      }

      if (request.path.startsWith('/api/profiles/sessions')) {
        return { limit: 50, offset: 0, sessions: pick(true), total: pick(true).length, ...uncovered }
      }

      return {}
    })
  } as unknown as Window['hermesDesktop']
})

afterEach(() => {
  Reflect.deleteProperty(window as Win, 'hermesDesktop')
  untombstoneSessions(['office-cron'])
  setConnection(null)
  _resetSidebarSnapshotForTests()
  _resetCoveredSessionRowsForTests()
  window.localStorage.clear()
})

const windowOn = (connectionId: string) =>
  setConnection({ baseUrl: `http://${connectionId}.test`, connectionId, mode: 'remote' } as unknown as HermesConnection)

const ids = (rows: { id: string }[]) => rows.map(r => r.id).sort()

it("keeps a device's chats while an answer from another device does not cover it, and drops them once one does", async () => {
  const { result } = renderHook(() => useSessionListActions({ profileScope: 'all' }))
  const office = row('office-chat', 'office')

  answer = { rows: [row('local-chat', undefined), row('studio-chat', 'studio'), office], uncovered: [] }
  await act(() => result.current.refreshSessions())
  expect(ids($sessions.get())).toEqual(['local-chat', 'office-chat', 'studio-chat'])

  // Office's gateway left (the window is on another device): its chats stay listed under it.
  answer = { rows: [row('local-chat', undefined), row('studio-chat', 'studio')], uncovered: ['office'] }
  await act(() => result.current.refreshSessions())
  await act(() => result.current.refreshSessions())
  expect(ids($sessions.get())).toEqual(['local-chat', 'office-chat', 'studio-chat'])

  // Office answered with no chats (or was removed, so it is no longer named): covered, its rows go.
  answer = { rows: [row('local-chat', undefined), row('studio-chat', 'studio')], uncovered: [] }
  await act(() => result.current.refreshSessions())
  expect(ids($sessions.get())).toEqual(['local-chat', 'studio-chat'])
})

it("keeps a device's chats through the issue's steps: window on it, on another device, then on a third", async () => {
  const { result } = renderHook(() => useSessionListActions({ profileScope: 'all' }))
  const all = [row('local-chat', undefined), row('studio-chat', 'studio'), row('office-chat', 'office')]

  // Step 1: the window on Office, then on This device, each answer covering every device.
  answer = { rows: all, uncovered: [] }
  windowOn('office')
  await act(() => result.current.refreshSessions())
  windowOn('local')
  await act(() => result.current.refreshSessions())

  // Step 2: Office's gateway leaves, the window moves to Studio and back, each move repainting
  // that device's cached list before its answer lands.
  answer = { rows: all.filter(r => r.connection_id !== 'office'), uncovered: ['office'] }
  windowOn('studio')
  await act(() => result.current.refreshSessions())
  windowOn('local')
  await act(() => result.current.refreshSessions())
  expect(ids($sessions.get())).toEqual(['local-chat', 'office-chat', 'studio-chat'])
})

it("carries a device's latest covered chats, not another device's older cached list of them", async () => {
  const { result } = renderHook(() => useSessionListActions({ profileScope: 'all' }))
  const local = row('owner', undefined)
  const studio = row('studio-chat', 'studio')

  // Studio's cached list holds Office's old chat; a later answer on This device covers Office: that
  // chat is gone and a new one exists. Office then goes offline and the window moves back to Studio.
  windowOn('studio')
  answer = { rows: [local, studio, row('archived', 'office')], uncovered: [] }
  await act(() => result.current.refreshSessions())
  windowOn('local')
  answer = { rows: [local, studio, row('new-chat', 'office')], uncovered: [] }
  await act(() => result.current.refreshSessions())
  windowOn('studio')
  answer = { rows: [local, studio], uncovered: ['office'] }
  await act(() => result.current.refreshSessions())
  expect(ids($sessions.get())).toEqual(['new-chat', 'owner', 'studio-chat'])

  // Office answers with no chats, then goes offline again: it stays empty after a switch.
  windowOn('local')
  answer = { rows: [local, studio], uncovered: [] }
  await act(() => result.current.refreshSessions())
  windowOn('studio')
  answer = { rows: [local, studio], uncovered: ['office'] }
  await act(() => result.current.refreshSessions())
  expect(ids($sessions.get())).toEqual(['owner', 'studio-chat'])
})

it("keeps a device's messaging threads through a messaging refresh and a load-more that do not cover it", async () => {
  const { result } = renderHook(() => useSessionListActions({ profileScope: 'all' }))

  answer = { rows: [row('local-tg', undefined, 'telegram'), row('office-tg', 'office', 'telegram')], uncovered: [] }
  await act(() => result.current.refreshSessions())
  expect(ids($messagingSessions.get())).toEqual(['local-tg', 'office-tg'])

  answer = { rows: [row('local-tg', undefined, 'telegram')], uncovered: ['office'] }
  await act(() => result.current.refreshMessagingSessions())
  expect(ids($messagingSessions.get())).toEqual(['local-tg', 'office-tg'])

  await act(() => result.current.loadMoreMessagingForPlatform('telegram'))
  expect(ids($messagingSessions.get())).toEqual(['local-tg', 'office-tg'])
  expect(requests.some(path => path.includes('source=telegram'))).toBe(true)
})

it('keeps the base behavior for an answer that names no coverage (single device, older main process)', async () => {
  const { result } = renderHook(() => useSessionListActions({ profileScope: 'all' }))

  answer = { rows: [row('local-chat', undefined), row('office-chat', 'office')] }
  await act(() => result.current.refreshSessions())
  answer = { rows: [row('local-chat', undefined)] }
  await act(() => result.current.refreshSessions())
  expect(ids($sessions.get())).toEqual(['local-chat'])
})

it('keeps an archived cron run off screen while its archive is in flight and its device is not answering', async () => {
  const { result } = renderHook(() => useSessionListActions({ profileScope: 'all' }))

  answer = { cron: [row('office-cron', 'office', 'cron')], rows: [], uncovered: [] }
  await act(() => result.current.refreshSessions())
  expect(ids($cronSessions.get())).toEqual(['office-cron'])

  // What archiving does before its request settles: drop the row, tombstone it.
  dropListedSession('office-cron')
  tombstoneSessions(['office-cron'])

  answer = { cron: [], rows: [], uncovered: ['office'] }
  await act(() => result.current.refreshSessions())
  expect(ids($cronSessions.get())).toEqual([])
})
