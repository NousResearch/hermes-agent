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

it('never lets a slow earlier link take the focus from a later one', async () => {
  let answerSlow!: () => void
  const slow = new Promise<void>(resolve => (answerSlow = resolve))
  $connectionsRegistry.set({ connections: [{ id: 'gw-a' }, { id: 'gw-b' }] } as DesktopConnectionsRegistry)
  window.hermesDesktop = {
    api: vi.fn(async ({ path }: { path: string }) => {
      if (path.includes('/first')) {
        await slow
      }

      return { id: 'chat' }
    })
  } as unknown as Window['hermesDesktop']

  const first = openReferencedSession('first', gwA)
  await openReferencedSession('second', gwA)
  answerSlow()
  await first

  expect($sessionTiles.get().map(tile => tile.storedSessionId)).toEqual(['second'])
})
