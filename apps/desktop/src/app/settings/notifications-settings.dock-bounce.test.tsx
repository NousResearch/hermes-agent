import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { TRANSLATIONS } from '@/i18n'
import { dockBounceEnabled } from '@/store/dock-bounce'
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
  const toggle = screen.queryByRole('switch', { name })
  expect(Boolean(toggle)).toBe(visible)
  for (const portal of [true, false]) {
    expect(settingSearchTargets(TRANSLATIONS.en, portal, 'en').some(target => target.label === name)).toBe(visible)
  }

  if (toggle) {
    expect(toggle.getAttribute('aria-checked')).toBe('true')
    fireEvent.click(toggle)
    expect(toggle.getAttribute('aria-checked')).toBe('false')
    expect(localStorage.getItem(key)).toBe('false')
    expect($nativeNotifyPrefs.get().enabled).toBe(true)
    const master = screen.getByRole('switch', { name: 'Enable notifications' })
    fireEvent.click(master)
    expect(toggle.hasAttribute('disabled')).toBe(true)
    fireEvent.click(master)
    expect(toggle.getAttribute('aria-checked')).toBe('false')

    localStorage.setItem(key, 'true')
    act(() => {
      window.dispatchEvent(new StorageEvent('storage', { key }))
    })
    expect(toggle.getAttribute('aria-checked')).toBe('true')
  }
})

it('reports a failed save without showing the Dock bounce as disabled', () => {
  vi.spyOn(window.navigator, 'platform', 'get').mockReturnValue('MacIntel')
  dataset.hermesDesktopHost = 'electron'
  render(
    <MemoryRouter>
      <NotificationsSettings subpage="alerts" />
    </MemoryRouter>
  )
  const toggle = screen.getByRole('switch', { name: 'Bounce Dock icon' })
  vi.spyOn(pageStorage(), 'setItem').mockImplementationOnce(() => {
    throw new DOMException('Storage full', 'QuotaExceededError')
  })
  fireEvent.click(toggle)
  expect(notify).toHaveBeenCalledWith({ kind: 'error', message: TRANSLATIONS.en.settings.config.autosaveFailed })
  expect(toggle.getAttribute('aria-checked')).toBe('true')
  expect(dockBounceEnabled()).toBe(true)
  expect(localStorage.getItem(key)).toBeNull()
})
