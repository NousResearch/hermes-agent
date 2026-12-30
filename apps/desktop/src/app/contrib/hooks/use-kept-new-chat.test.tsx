// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { clearSessionDraft, stashSessionDraft } from '@/store/composer'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { setConnectionsRegistry } from '@/store/connections'
import { launchKeepsNewChat } from '@/store/left-on-new-chat'
import {
  $newChatProfile,
  $newChatRoute,
  isLegacyNewChatProfile,
  pinLegacyNewChatProfile,
  pinNewChatRoute
} from '@/store/profile'

import { useKeptNewChat } from './use-kept-new-chat'
import { useRememberedNavigation } from './use-remembered-navigation'

const shown = vi.hoisted(() => ({ mainWindow: true }))

vi.mock('@/store/windows', async original => ({
  ...(await original<Record<string, unknown>>()),
  isMainWindow: () => shown.mainWindow
}))

// An SSH connection that serves the backend profile `work` under its own name.
const WORK = { connectionId: 'vps', profile: 'default', targetProfile: 'work' }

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
  $connectionsRegistry.set(null)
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

it('gives an unsent new chat back to a profile that has no saved connection', () => {
  pinLegacyNewChatProfile('work')
  stashSessionDraft(null, 'for work on this device', [])
  launch({ userActed: true }).unmount()
  forgetPin()

  launch()

  expect(isLegacyNewChatProfile('work')).toBe(true)
})

it('keeps the text but not the agent when its connection was removed', () => {
  pinNewChatRoute(WORK)
  stashSessionDraft(null, 'for work on the VPS', [])
  launch({ userActed: true }).unmount()
  launch()

  act(() => setConnectionsRegistry({ connections: [], primary: 'local', secureTokenStorage: true, version: 2 }))

  expect($newChatRoute.get()).toBeNull()
  expect(launchKeepsNewChat()).toBe(true)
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
