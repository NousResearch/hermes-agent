import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { TRANSLATIONS } from '@/i18n'
import { dockBounceMode } from '@/store/dock-bounce'
import { $nativeNotifyPrefs } from '@/store/native-notifications'
import { notify } from '@/store/notifications'
import { pageStorage } from '@/test/page-storage'

import { NotificationsSettings } from './notifications-settings'
import { settingSearchTargets } from './settings-manifest'

vi.mock('@/store/notifications', () => ({ notify: vi.fn() }))

const initial = $nativeNotifyPrefs.get()
const key = 'hermes.desktop.dockBounce'
const saved = localStorage.getItem(key)
const { dataset } = window.document.documentElement
const host = dataset.hermesDesktopHost

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  $nativeNotifyPrefs.set(initial)
  if (saved === null) {
    localStorage.removeItem(key)
  } else {
    localStorage.setItem(key, saved)
  }
  window.dispatchEvent(new StorageEvent('storage', { key }))
  if (host === undefined) {
    delete dataset.hermesDesktopHost
  } else {
    dataset.hermesDesktopHost = host
  }
})

it.each([
  ['MacIntel', 'electron', true],
  ['Win32', 'electron', false],
  ['Linux x86_64', 'electron', false],
  ['MacIntel', 'browser', false]
] as const)('gates the Dock setting and its search result on %s / %s', (platform, desktopHost, visible) => {
  vi.spyOn(window.navigator, 'platform', 'get').mockReturnValue(platform)
  dataset.hermesDesktopHost = desktopHost
  render(
    <MemoryRouter>
      <NotificationsSettings subpage="alerts" />
    </MemoryRouter>
  )

  const name = 'Bounce Dock icon'
  expect(Boolean(screen.queryByRole('group', { name }))).toBe(visible)
  for (const portal of [true, false]) {
    expect(settingSearchTargets(TRANSLATIONS.en, portal, 'en').some(target => target.label === name)).toBe(visible)
  }
})

/** The three choices, and the one shown as picked. */
function dockChoices() {
  const group = within(screen.getByRole('group', { name: 'Bounce Dock icon' }))

  return {
    choice: (name: string) => group.getByRole('button', { name }),
    disabled: () => group.getAllByRole('button').every(button => button.hasAttribute('disabled')),
    picked: () => group.getByRole('button', { pressed: true }).textContent
  }
}

it('bounces until opened by default, and saves the chosen mode without touching the other alerts', () => {
  vi.spyOn(window.navigator, 'platform', 'get').mockReturnValue('MacIntel')
  dataset.hermesDesktopHost = 'electron'
  render(
    <MemoryRouter>
      <NotificationsSettings subpage="alerts" />
    </MemoryRouter>
  )
  const dock = dockChoices()
  expect(dock.picked()).toBe('Until opened')

  for (const [name, mode] of [
    ['Off', 'off'],
    ['Until opened', 'persistent'],
    ['Once', 'once']
  ]) {
    fireEvent.click(dock.choice(name))
    expect(dock.picked()).toBe(name)
    expect(localStorage.getItem(key)).toBe(mode)
    expect(dockBounceMode()).toBe(mode)
  }

  expect($nativeNotifyPrefs.get().enabled).toBe(true)
  const master = screen.getByRole('switch', { name: 'Enable notifications' })
  fireEvent.click(master)
  expect(dock.disabled()).toBe(true)
  fireEvent.click(master)
  expect(dock.disabled()).toBe(false)
  expect(dock.picked()).toBe('Once')

  // A peer window's choice shows up here.
  localStorage.setItem(key, 'off')
  act(() => {
    window.dispatchEvent(new StorageEvent('storage', { key }))
  })
  expect(dock.picked()).toBe('Off')
})

it('reports a failed save and keeps showing the previous mode', () => {
  vi.spyOn(window.navigator, 'platform', 'get').mockReturnValue('MacIntel')
  dataset.hermesDesktopHost = 'electron'
  render(
    <MemoryRouter>
      <NotificationsSettings subpage="alerts" />
    </MemoryRouter>
  )
  const dock = dockChoices()
  vi.spyOn(pageStorage(), 'setItem').mockImplementationOnce(() => {
    throw new DOMException('Storage full', 'QuotaExceededError')
  })
  fireEvent.click(dock.choice('Once'))
  expect(notify).toHaveBeenCalledWith({ kind: 'error', message: TRANSLATIONS.en.settings.config.autosaveFailed })
  expect(dock.picked()).toBe('Until opened')
  expect(dockBounceMode()).toBe('persistent')
  expect(localStorage.getItem(key)).toBeNull()
})
