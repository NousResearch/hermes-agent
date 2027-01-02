import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { group } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup } from '@/components/pane-shell/tree/store'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'
import { setLastFocusedChat } from '@/store/last-focused-chat'
import { $launchRestore } from '@/store/launch-restore'
import { $selectedStoredSessionId, setSessions } from '@/store/session'
import { $focusedTreePaneId } from '@/store/session-focus'
import { $botChatSessionIds, $sessionTiles } from '@/store/session-states'
import { $shellChoice } from '@/store/shell-variant'

import { makeSessionInfo } from '../../../test/session-info'

import { useRememberedNavigation } from './use-remembered-navigation'

const main = makeSessionInfo({ connection_id: 'local', id: 'main', profile: 'default' })

const launch = (navigate: () => void, sessions = [main]) =>
  renderHook(() =>
    useRememberedNavigation({
      activeProfile: 'default',
      locationPathname: '/',
      navigate,
      profileReady: true,
      resumeExhaustedSessionId: null,
      resumeLastSession: true,
      routedSessionId: null,
      sessions
    })
  )

const settle = () => act(async () => void (await new Promise(resolve => setTimeout(resolve))))

beforeEach(() => {
  window.localStorage.clear()
  // Tabs belong to the window in the redesign; classic keeps a strip per agent.
  $shellChoice.set(true)
  $launchRestore.set('pending')
  $selectedStoredSessionId.set(null)
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  $sessionTiles.set([])
  $botChatSessionIds.set(new Set())
  $connectionsRegistry.set(null)
  $fleetRoster.set(null)
  delete (window as { hermesDesktop?: unknown }).hermesDesktop
  $selectedStoredSessionId.set(null)
  setSessions([])
})

it('keeps the tab in front when the main chat is only reopened later', async () => {
  setSessions([main])
  setLastFocusedChat('main', main)
  $sessionTiles.set([{ ownerRoute: { connectionId: 'local', profile: 'work' }, storedSessionId: 'tab' }])
  $layoutTree.set(group(['workspace', 'session-tile:tab'], { active: 'session-tile:tab', id: 'zone' }))
  noteActiveTreeGroup(null)
  const navigate = vi.fn(() => $selectedStoredSessionId.set('main'))
  launch(navigate)
  await settle()

  expect(navigate).toHaveBeenCalledOnce()
  expect($focusedTreePaneId.get()).toBe('session-tile:tab')
})

it('never asks a sleeping Cloud machine for its Bot Chat, and reopens it once that machine is awake', async () => {
  const bot = makeSessionInfo({ connection_id: 'cloud', hidden: true, id: 'bot', profile: 'work' })
  const api = vi.fn(async () => bot)
  window.hermesDesktop = { api } as never
  $botChatSessionIds.set(new Set(['bot']))
  setLastFocusedChat('bot', bot)
  const navigate = vi.fn()
  launch(navigate, [])
  await settle()
  // The saved machines are not read yet, so nothing says whether this one sleeps.
  expect(api).not.toHaveBeenCalled()

  const cloud = { cloudAccountId: 'account', cloudMachineId: 'machine', id: 'cloud', kind: 'remote' }
  act(() => $connectionsRegistry.set({ connections: [cloud], primary: 'local' } as never))
  await settle()
  expect(api).not.toHaveBeenCalled()

  act(() => $fleetRoster.set({ sources: [{ connectionId: 'cloud', reachable: true }] } as never))
  await settle()
  expect(api).toHaveBeenCalledOnce()
  expect(navigate).toHaveBeenCalledWith('/bot', { replace: true })
})
