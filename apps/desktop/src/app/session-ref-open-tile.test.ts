// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry } from '@/global'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $sessionTiles } from '@/store/session-states'
import { $shellChoice } from '@/store/shell-variant'

import { openReferencedSession } from './session-ref-scope'

const gwA = { connectionId: 'gw-a', profile: 'default' }
const gwB = { connectionId: 'gw-b', profile: 'default' }

afterEach(() => {
  $sessionTiles.set([])
  $connectionsRegistry.set(null)
  $shellChoice.set(null)
  clearNotifications()
})

it('never turns the open tile of another machine into the linked chat in classic', async () => {
  $shellChoice.set(false)
  $connectionsRegistry.set({ connections: [{ id: 'gw-a' }, { id: 'gw-b' }] } as DesktopConnectionsRegistry)
  window.hermesDesktop = { api: vi.fn(async () => ({ id: 'shared' })) } as unknown as Window['hermesDesktop']
  $sessionTiles.set([{ dir: 'center', ownerRoute: gwB, storedSessionId: 'shared', workspaceMode: 'sessions' }] as never)

  await openReferencedSession('shared', gwA)

  expect($sessionTiles.get().map(tile => tile.ownerRoute)).toEqual([gwB])
  expect($notifications.get().map(notice => notice.title)).toEqual(["Couldn't open this chat"])

  // The same machine's link still fronts it.
  clearNotifications()
  await openReferencedSession('shared', gwB)

  expect($sessionTiles.get().map(tile => tile.ownerRoute)).toEqual([gwB])
  expect($notifications.get()).toEqual([])
})
