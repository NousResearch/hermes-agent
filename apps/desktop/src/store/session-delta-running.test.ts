import { expect, it, vi } from 'vitest'

import { agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { $portalNoProjectPreviewSessions, setPortalNoProjectPreviewSessions } from '@/store/portal-projects-carried'
import { $projectTree } from '@/store/projects'
import { $sessions, setSessions } from '@/store/session'
import { makeSessionInfo as makeSession } from '@/test/session-info'

const getSessionMock = vi.hoisted(() => vi.fn())

vi.mock('@/hermes', async original => ({ ...(await original<object>()), getSession: getSessionMock }))

import { applySessionsChangeDelta } from './session-delta-patch'

it('preserves is_running across mid-turn deltas and clears it when the backend reports is_running=false (#175950)', async () => {
  const owner = { connectionId: null, profile: 'default' }
  const ownerKey = agentSidebarKey(owner)
  const homeRunning = makeSession({ id: 'cli-run', is_active: true, is_running: true, last_active: 1000 })
  setSessions([makeSession({ id: 'cli-run', is_active: true, last_active: 1000 })])
  setPortalNoProjectPreviewSessions(owner, [homeRunning])
  $projectTree.set([
    {
      id: '__no_project__',
      isNoProject: true,
      label: 'Home',
      lastActive: 1000,
      path: '',
      previewSessions: [homeRunning],
      repos: [],
      sessionCount: 1,
      sessionIds: ['cli-run']
    }
  ])

  const notice = {
    connectionId: null,
    deletedIds: new Set<string>(),
    fullRefresh: false,
    profile: 'default',
    sessionIds: new Set(['cli-run']),
    treeChanged: false
  }

  // Older backend delta (omits is_running) during a live turn must not clear cached is_running=true.
  getSessionMock.mockResolvedValueOnce(
    makeSession({ id: 'cli-run', is_active: true, last_active: 1010, message_count: 3 })
  )
  await applySessionsChangeDelta([notice], 'local')
  expect($portalNoProjectPreviewSessions.get()[ownerKey]?.[0]?.is_running).toBe(true)
  expect($projectTree.get()[0]?.previewSessions?.[0]?.is_running).toBe(true)

  // New backend end-of-turn delta (is_running=false, 300s is_active still true) clears is_running immediately.
  getSessionMock.mockResolvedValueOnce(
    makeSession({ id: 'cli-run', is_active: true, is_running: false, last_active: 1020, message_count: 4 })
  )
  await applySessionsChangeDelta([notice], 'local')
  expect($sessions.get().find(r => r.id === 'cli-run')?.is_running).toBe(false)
  expect($portalNoProjectPreviewSessions.get()[ownerKey]?.[0]?.is_running).toBe(false)
  expect($projectTree.get()[0]?.previewSessions?.[0]?.is_running).toBe(false)
})
