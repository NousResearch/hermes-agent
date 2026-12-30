// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { clearSessionDraft, stashSessionDraft } from '@/store/composer'
import { launchKeepsNewChat } from '@/store/launch-restore'
import { $newChatProfile, $newChatRoute, pinNewChatRoute } from '@/store/profile'

import { useKeptNewChat } from './use-kept-new-chat'
import { useRememberedNavigation } from './use-remembered-navigation'

const shown = vi.hoisted(() => ({ mainWindow: true }))

vi.mock('@/store/windows', async original => ({
  ...(await original<Record<string, unknown>>()),
  isMainWindow: () => shown.mainWindow
}))

const WORK = { connectionId: 'vps', profile: 'work' }

const launch = (over: Partial<Parameters<typeof useKeptNewChat>[0]> = {}) =>
  renderHook(useKeptNewChat, {
    initialProps: { locationPathname: '/', profileReady: false, userActed: false, ...over }
  })

const forgetPin = () => {
  $newChatRoute.set(null)
  $newChatProfile.set(null)
}

beforeEach(() => {
  shown.mainWindow = true
  window.localStorage.clear()
  forgetPin()
})

afterEach(() => {
  cleanup()
  clearSessionDraft(null)
  forgetPin()
})

it('gives an unsent new chat back to the agent it was for, before the gateway answers', () => {
  pinNewChatRoute(WORK)
  stashSessionDraft(null, 'for work on the VPS', [])
  launch({ userActed: true }).unmount()
  forgetPin()

  launch()

  expect($newChatRoute.get()).toMatchObject(WORK)
})

it('names no agent once the user left the new chat for another one', () => {
  pinNewChatRoute(WORK)
  stashSessionDraft(null, 'for work on the VPS', [])
  const window1 = launch({ userActed: true })
  // Settings opens over the new chat; a chat replaces it.
  window1.rerender({ locationPathname: '/settings', profileReady: false, userActed: true })
  expect(launchKeepsNewChat()).toBe(true)
  window1.rerender({ locationPathname: '/some-chat', profileReady: false, userActed: true })
  expect(launchKeepsNewChat()).toBe(false)
  window1.unmount()
  forgetPin()

  launch()

  expect($newChatRoute.get()).toBeNull()
})

it('a chat opened in its own window leaves the unsent new chat of the main window alone', () => {
  const open = (locationPathname: string) =>
    renderHook(() =>
      useRememberedNavigation({
        activeProfile: 'default',
        locationPathname,
        navigate: vi.fn(),
        profileReady: true,
        resumeExhaustedSessionId: null,
        resumeLastSession: true,
        routedSessionId: locationPathname.slice(1) || null,
        sessions: []
      })
    )

  open('/')
  act(() => void window.dispatchEvent(new Event('pointerdown')))
  stashSessionDraft(null, 'typed in the main window', [])
  expect(launchKeepsNewChat()).toBe(true)

  shown.mainWindow = false
  open('/some-chat')
  // Nor does that window take the new chat for its own.
  expect(launchKeepsNewChat()).toBe(false)

  shown.mainWindow = true
  expect(launchKeepsNewChat()).toBe(true)
})
