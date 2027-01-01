// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { useEffect } from 'react'
import { HashRouter, useLocation, useNavigate } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

vi.mock('@/themes/context', () => ({
  useTheme: () => ({ resolvedMode: 'dark' as const, setMode: () => undefined })
}))

import { SimplifiedGlobalNav } from '@/app/chat/sidebar/simplified-global-nav'
import { useKeybinds } from '@/app/hooks/use-keybinds'
import { group, split } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup } from '@/components/pane-shell/tree/store'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { resetBinding, setBinding } from '@/store/keybinds'
import { $selectedStoredSessionId } from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { _resetUserSessionOpenForTests } from '@/store/session-open-intent'
import { $sessionTiles } from '@/store/session-states'
import { $shellChoice } from '@/store/shell-variant'

import {
  navigateToWorkspacePage,
  NEW_CHAT_ROUTE,
  noteChatAddress,
  sessionRoute,
  syncWorkspaceRoute
} from '../routes'
import { SESSION_VISIT_STATE_KEY } from '../shell/session-history'

const CHAT = sessionRoute('main', { connectionId: 'remote', profile: 'work' })

let goTo: (to: string) => void

function Harness({ rail }: { rail: boolean }) {
  const navigate = useNavigate()
  const { pathname, search } = useLocation()

  goTo = navigate
  useEffect(() => {
    noteChatAddress(pathname, search)
    syncWorkspaceRoute(pathname)
  }, [pathname, search])
  useKeybinds({
    archiveSelectedSession: () => undefined,
    openNewSessionTab: () => undefined,
    requestGateway: <T,>() => Promise.resolve(undefined as T),
    startFreshSession: () => undefined,
    toggleCommandCenter: () => undefined,
    toggleSelectedPin: () => undefined
  })

  return (
    <>
      {rail && <SimplifiedGlobalNav onNavigate={item => item.route && navigateToWorkspacePage(navigate, item.route)} />}
      <input aria-label="Search settings" />
      <output data-testid="route">{pathname + search}</output>
    </>
  )
}

function mount(route: string, { rail = true } = {}) {
  window.history.replaceState(null, '', `#${route}`)
  render(
    <HashRouter>
      <RootTooltipProvider>
        <Harness rail={rail} />
      </RootTooltipProvider>
    </HashRouter>
  )
}

const route = () => screen.getByTestId('route').textContent

const pressChats = (target: Element | Window = window) =>
  fireEvent.keyDown(target, { code: 'KeyC', ctrlKey: true, key: 'C', shiftKey: true })

async function visit(to: string) {
  act(() => goTo(to))
  await waitFor(() => expect(route()).toBe(to))
}

beforeEach(() => {
  $shellChoice.set(true)
  $selectedStoredSessionId.set('main')
  setBinding('nav.chats', ['mod+shift+c'])
})

afterEach(() => {
  cleanup()
  resetBinding('nav.chats')
  $shellChoice.set(null)
  $selectedStoredSessionId.set(null)
  $sessionTiles.set([])
  $layoutTree.set(null)
  noteActiveTreeGroup(null)
  syncWorkspaceRoute(NEW_CHAT_ROUTE)
  _resetUserSessionOpenForTests()
})

it.each(['/settings', '/settings?tab=keybinds', '/capabilities', '/profiles'])(
  'returns from %s to the chat exactly as it was addressed',
  async page => {
    mount(CHAT)
    await visit(page)

    pressChats()
    await waitFor(() => expect(route()).toBe(CHAT))
  }
)

it('leaves a page nested under a plugin page, which has no route of its own', async () => {
  mount(CHAT)
  await visit('/board/settings')

  pressChats()
  await waitFor(() => expect(route()).toBe(sessionRoute('main')))
})

it('works while a field on the page has focus', async () => {
  mount(CHAT)
  await visit('/settings')

  const search = screen.getByRole('textbox', { name: 'Search settings' })
  search.focus()
  pressChats(search)
  await waitFor(() => expect(route()).toBe(CHAT))
})

it('brings back the split tab that was in front, as the Chats button does', async () => {
  $sessionTiles.set([{ runtimeId: 'side-runtime', storedSessionId: 'side' }])
  $layoutTree.set(
    split('row', [group(['workspace'], { id: 'primary' }), group(['session-tile:side'], { id: 'side-group' })])
  )
  noteActiveTreeGroup('side-group')
  mount(CHAT)
  await visit('/capabilities')
  expect($focusedStoredSessionId.get()).toBe('main')

  pressChats()
  await waitFor(() => expect(route()).toBe(CHAT))
  expect($focusedStoredSessionId.get()).toBe('side')
  // The visit rides the return's own entry, so Back and Forward replay the tab.
  expect(window.history.state?.usr?.[SESSION_VISIT_STATE_KEY]).toMatchObject({ sessionId: 'side' })
})

it('opens a new chat when there is none to return to', async () => {
  $selectedStoredSessionId.set(null)
  mount('/settings')

  pressChats()
  await waitFor(() => expect(route()).toBe(NEW_CHAT_ROUTE))
})

it('leaves history alone when a chat is already on screen', async () => {
  mount('/settings')
  await visit(CHAT)
  const entry = window.history.state

  pressChats()
  expect(route()).toBe(CHAT)
  expect(window.history.state).toEqual(entry)
})

it('returns to the chat as it was addressed in the classic shell, which has no rail', async () => {
  $shellChoice.set(false)
  mount(CHAT, { rail: false })
  await visit('/settings')

  pressChats()
  await waitFor(() => expect(route()).toBe(CHAT))
})
