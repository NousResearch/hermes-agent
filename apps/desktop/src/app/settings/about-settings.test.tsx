import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { DesktopVersionInfo, HermesConnection } from '@/global'
import { en } from '@/i18n/en'
import type * as SessionStore from '@/store/session'
import { $connection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import type * as UpdatesStore from '@/store/updates'
import { $desktopVersion, checkBackendUpdates, refreshDesktopVersion } from '@/store/updates'

import { AboutSettings } from './about-settings'

vi.mock('@/store/session', async (importOriginal): Promise<Record<string, unknown>> => {
  const actual = await importOriginal<typeof SessionStore>()
  const { atom } = await import('nanostores')

  return { ...actual, $connection: atom<HermesConnection | null>(null) }
})

vi.mock('@/store/updates', async (importOriginal): Promise<Record<string, unknown>> => {
  const actual = await importOriginal<typeof UpdatesStore>()
  const { atom } = await import('nanostores')

  return {
    ...actual,
    $desktopVersion: atom<DesktopVersionInfo | null>(null),
    checkBackendUpdates: vi.fn(),
    refreshDesktopVersion: vi.fn().mockResolvedValue(null)
  }
})

beforeEach(() => {
  vi.clearAllMocks()
  $connection.set(null)
  $desktopVersion.set({
    appVersion: '1.2.3',
    electronVersion: '40',
    nodeVersion: '26',
    platform: 'linux',
    hermesRoot: '/test/hermes',
    installId: 'test-install'
  })
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
})

it.each([false, true])('keeps Unitalk About controls hidden in shell=%s', shell => {
  $shellChoice.set(shell)
  render(<AboutSettings />)

  expect(screen.getByRole('heading', { name: en.updates.appName })).toBeTruthy()
  expect(screen.getByText(en.updates.version('1.2.3'))).toBeTruthy()
  expect(screen.getByText(/Your AI collaborator that works in your tools/)).toBeTruthy()
  expect(screen.queryByRole('button', { name: en.updates.updateNow })).toBeNull()
  expect(screen.queryByRole('button', { name: en.updates.checkNow })).toBeNull()
  expect(screen.queryByRole('combobox')).toBeNull()
  expect(refreshDesktopVersion).toHaveBeenCalledOnce()
  expect(checkBackendUpdates).not.toHaveBeenCalled()
})

it('still identifies the fixed package channel without a selector', () => {
  $desktopVersion.set({ ...$desktopVersion.get()!, channel: 'canary' })
  render(<AboutSettings />)

  expect(screen.getByText(`${en.updates.version('1.2.3')} · ${en.updates.channels.canary}`)).toBeTruthy()
  expect(screen.queryByRole('combobox')).toBeNull()
})

it('does not refresh update state when opening the explicit uninstall page', () => {
  render(<AboutSettings subpage="uninstall" />)

  expect(refreshDesktopVersion).not.toHaveBeenCalled()
})
