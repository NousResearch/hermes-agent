import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { group } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup } from '@/components/pane-shell/tree/store'
import { setLastFocusedChat } from '@/store/last-focused-chat'
import { $launchRestore } from '@/store/launch-restore'
import { $selectedStoredSessionId, setSessions } from '@/store/session'
import { $focusedTreePaneId } from '@/store/session-focus'
import { $sessionTiles } from '@/store/session-states'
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
