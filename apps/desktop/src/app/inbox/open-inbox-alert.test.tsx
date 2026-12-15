import { act } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, expect, it, vi } from 'vitest'

import { paneMirror } from '@/app/chat/pane-mirror'
import { sessionRoute, syncWorkspaceRoute } from '@/app/routes'
import { group } from '@/components/pane-shell/tree/model'
import * as tree from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import type * as InboxStore from '@/store/inbox'
import type { InboxItem } from '@/store/inbox'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $selectedStoredSessionId, $sessionResumeRequest } from '@/store/session'
import { $sessionTiles, closeSessionTile, discardSessionTile, openSessionTile } from '@/store/session-states'

import { openInboxAlert, openInboxItem } from './open-inbox-alert'

const { markInboxItemReadOnceDisplayed, resolveInboxAlert } = vi.hoisted(() => ({
  markInboxItemReadOnceDisplayed: vi.fn(),
  resolveInboxAlert: vi.fn()
}))

vi.mock('@/store/inbox', async importOriginal => ({
  ...(await importOriginal<typeof InboxStore>()),
  markInboxItemReadOnceDisplayed,
  resolveInboxAlert
}))

const originalBridge = window.hermesDesktop

const item: InboxItem = {
  delivered_at: 1_800_000_000,
  job_id: 'job-1',
  job_name: 'Stretch',
  preview: 'Time to stretch',
  running: false,
  read_revision: 7,
  session_id: 'run-1',
  unread: true
}

const hubOwner = { connectionId: 'hub', mode: 'local' as const, profile: 'default' }
const miniOwner = { connectionId: 'mini', mode: 'remote' as const, profile: 'default' }

beforeAll(() => {
  const dispose = registry.register({
    area: 'panes',
    data: { placement: 'main', uncloseable: true },
    id: 'workspace',
    render: () => null,
    title: 'Chat'
  })

  tree.watchContributedPanes()
  paneMirror({
    source: $sessionTiles,
    key: tile => tile.storedSessionId,
    prefix: 'session-tile',
    dir: () => 'center',
    minWidth: '20rem',
    title: id => id,
    render: () => null,
    close: closeSessionTile
  })()

  return dispose
})

let openSessionWindow: ReturnType<typeof vi.fn>

beforeEach(() => {
  window.localStorage.clear()
  tree.declareDefaultTree(group(['workspace'], { active: 'workspace', id: 'main' }))
  tree.$layoutTree.set(group(['workspace'], { active: 'workspace', id: 'main' }))
  $selectedStoredSessionId.set('main-chat')
  syncWorkspaceRoute('/main-chat')
  // The Inbox on screen is Mini's.
  $connection.set({ connectionId: 'mini', mode: 'remote', profile: 'default' } as never)
  $activeGatewayProfile.set('default')
  openSessionWindow = vi.fn().mockResolvedValue({ ok: true })
  window.hermesDesktop = { openSessionWindow } as unknown as Window['hermesDesktop']
  markInboxItemReadOnceDisplayed.mockReset()
  resolveInboxAlert.mockReset()
})

afterEach(() => {
  for (const tile of $sessionTiles.get()) {
    discardSessionTile(tile.storedSessionId)
  }

  $selectedStoredSessionId.set(null)
  $sessionResumeRequest.set(null)
  $connection.set(null)
  window.hermesDesktop = originalBridge
  syncWorkspaceRoute('/')
})

it("never reveals another machine's same-id tile for a result: it pops out as its owner, with no receipt here", async () => {
  openSessionTile('run-1', 'center', 'workspace', undefined, { ownerRoute: hubOwner, workspaceMode: 'sessions' })
  tree.revealTreePane('workspace')

  await act(async () => {
    openInboxItem(item, 'default', vi.fn())
    await Promise.resolve()
    await Promise.resolve()
  })

  expect(tree.isPaneVisible('session-tile:run-1')).toBe(false)
  expect($sessionTiles.get().find(tile => tile.storedSessionId === 'run-1')?.ownerRoute).toEqual(hubOwner)
  expect(openSessionWindow).toHaveBeenCalledWith('run-1', { connectionId: 'mini', profile: 'default', watch: undefined })
  expect(markInboxItemReadOnceDisplayed).not.toHaveBeenCalled()
})

it('an alert whose agent was switched away while it resolved opens nothing: no receipt, no resume', async () => {
  const navigate = vi.fn()

  resolveInboxAlert.mockImplementationOnce(async () => {
    // The user switches the window to the Hub while the lookup is in flight.
    $connection.set({ connectionId: 'hub', mode: 'local', profile: 'default' } as never)

    return { item, kind: 'open', profile: 'default' }
  })

  await act(async () => {
    expect(await openInboxAlert('inbox:alert', navigate, '/main-chat')).toBe(true)
  })

  expect(markInboxItemReadOnceDisplayed).not.toHaveBeenCalled()
  expect($sessionResumeRequest.get()).toBeNull()
  expect(navigate).not.toHaveBeenCalled()
  expect(navigate).not.toHaveBeenCalledWith(expect.stringContaining('run-1'), expect.anything())
})

it("closes Settings over the workspace when an alert focuses the result's own tile, and arms its receipt", async () => {
  const navigate = vi.fn()

  openSessionTile('run-1', 'center', 'workspace', undefined, { ownerRoute: miniOwner, workspaceMode: 'sessions' })
  tree.revealTreePane('workspace')
  resolveInboxAlert.mockResolvedValueOnce({ item, kind: 'open', profile: 'default' })

  await act(async () => {
    await openInboxAlert('inbox:alert', navigate, '/settings')
  })

  expect(tree.isPaneVisible('session-tile:run-1')).toBe(true)
  expect(navigate).toHaveBeenCalledWith(sessionRoute('main-chat'), { replace: true })
  expect(markInboxItemReadOnceDisplayed).toHaveBeenCalledWith('run-1', expect.any(Function), { seen: 7 })
  expect($sessionResumeRequest.get()).toMatchObject({
    ownerRoute: { connectionId: 'mini', profile: 'default' },
    sessionId: 'run-1'
  })
  expect(openSessionWindow).not.toHaveBeenCalled()
})
