import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { DesktopUninstallSummary } from '@/global'
import { I18nProvider, TRANSLATIONS, useI18n } from '@/i18n'
import type { I18nContextValue } from '@/i18n'
import { en } from '@/i18n/en'
import { $shellChoice } from '@/store/shell-variant'

import { UninstallSection } from './uninstall-section'

let i18n: I18nContextValue

function Surface(): React.JSX.Element {
  i18n = useI18n()

  return <UninstallSection />
}

function summary(allowed: boolean): DesktopUninstallSummary {
  return {
    code_removal_allowed: allowed,
    native_removal_instructions: allowed
      ? null
      : 'Quit the app and drag Hermes Agent.app from /Applications to the Trash.',
    hermes_home: '/test/home',
    agent_installed: true,
    gui_installed: true,
    source_built_artifacts: [],
    packaged_app_paths: [],
    userdata_dir: '/test/desktop',
    userdata_exists: true,
    platform: 'linux'
  }
}

beforeEach((): void => {
  $shellChoice.set(false)
})

afterEach((): void => {
  cleanup()
  $shellChoice.set(null)
  vi.unstubAllGlobals()
})

it.each(['missing-policy', 'probe-failed', 'loading'] as const)(
  'does not offer uninstall actions when ownership is %s',
  async (state: 'missing-policy' | 'probe-failed' | 'loading'): Promise<void> => {
    const getSummary: ReturnType<typeof vi.fn> = vi.fn(async (): Promise<DesktopUninstallSummary> => {
      if (state === 'probe-failed') {
        throw new Error('IPC unavailable')
      }

      if (state === 'loading') {
        return new Promise<DesktopUninstallSummary>((): void => {})
      }

      if (state === 'missing-policy') {
        const { code_removal_allowed: _ignored, ...oldSummary }: ReturnType<typeof summary> = summary(true)

        return oldSummary as DesktopUninstallSummary
      }

      return summary(false)
    })

    const run: ReturnType<typeof vi.fn> = vi.fn()

    vi.stubGlobal('hermesDesktop', { uninstall: { summary: getSummary, run } })
    await act(async (): Promise<void> => {
      render(<UninstallSection />)
    })
    expect(getSummary).toHaveBeenCalledOnce()
    expect(screen.queryByText('Uninstall Hermes')).toBeNull()
    expect(screen.queryByRole('button', { name: /Uninstall/ })).toBeNull()
    expect(screen.queryByText('Danger zone')).toBeNull()
    expect(run).not.toHaveBeenCalled()
  }
)

it('keeps owned-install removal modes and confirms the selected mode', async (): Promise<void> => {
  const run: ReturnType<typeof vi.fn> = vi.fn().mockResolvedValue({ ok: true })
  vi.stubGlobal('hermesDesktop', {
    uninstall: { summary: async (): Promise<DesktopUninstallSummary> => summary(true), run }
  })
  render(<UninstallSection />)
  fireEvent.click(await screen.findByRole('button', { name: /Uninstall Chat GUI only/ }))
  expect(run).not.toHaveBeenCalled()
  expect(
    screen
      .getByRole('button', { name: 'Cancel' })
      .compareDocumentPosition(screen.getByRole('button', { name: 'Yes, uninstall' })) & Node.DOCUMENT_POSITION_FOLLOWING
  ).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'Yes, uninstall' }))
  await waitFor((): void => {
    expect(run).toHaveBeenCalledWith('gui')
  })
})

it.each(['gui', 'lite', 'full'] as const)(
  'localizes confirmation for %s without changing mode or running before confirmation',
  async (mode: 'gui' | 'lite' | 'full'): Promise<void> => {
    const run: ReturnType<typeof vi.fn> = vi.fn().mockResolvedValue({ ok: false })
    vi.stubGlobal('hermesDesktop', {
      uninstall: { summary: async (): Promise<DesktopUninstallSummary> => summary(true), run }
    })
    render(
      <I18nProvider configClient={null} initialLocale="zh">
        <Surface />
      </I18nProvider>
    )
    const zh: (typeof TRANSLATIONS)['zh']['settings']['uninstallSection'] = TRANSLATIONS.zh.settings.uninstallSection
    await screen.findByText(zh.uninstallHermes)
    fireEvent.click(screen.getByRole('button', { name: new RegExp(zh.options[mode].title) }))
    expect(screen.getByText(zh.confirmBody(zh.options[mode].consequence))).toBeTruthy()
    expect(run).not.toHaveBeenCalled()
    await act((): Promise<void> => i18n.setLocale('ja'))
    const ja: (typeof TRANSLATIONS)['ja']['settings']['uninstallSection'] = TRANSLATIONS.ja.settings.uninstallSection
    expect(screen.getByText(ja.confirmBody(ja.options[mode].consequence))).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: ja.yesUninstall }))
    expect(run).toHaveBeenCalledWith(mode)
  }
)

it('renders structured native steps in the selected locale without parsing English or losing the path', async () => {
  vi.stubGlobal('hermesDesktop', {
    uninstall: {
      summary: async () => ({
        ...summary(false),
        native_removal: { kind: 'mac', bundle: 'Hermes Canary.app', folder: '/Users/Test Apps' }
      })
    }
  })
  render(
    <I18nProvider configClient={null} initialLocale="ru">
      <Surface />
    </I18nProvider>
  )
  expect(
    await screen.findByText('Закройте приложение и переместите Hermes Canary.app из папки /Users/Test Apps в корзину.')
  ).toBeTruthy()
  await act(() => i18n.setLocale('de'))
  expect(screen.getByText(/Beende die App und ziehe Hermes Canary.app aus \/Users\/Test Apps/)).toBeTruthy()
})

it('shows native removal steps, data location, and Apps settings on a managed Windows install', async (): Promise<void> => {
  const run: ReturnType<typeof vi.fn> = vi.fn()
  const openAppsSettings: ReturnType<typeof vi.fn> = vi.fn().mockResolvedValue(undefined)

  vi.stubGlobal('hermesDesktop', {
    uninstall: {
      summary: async (): Promise<DesktopUninstallSummary> => ({
        ...summary(false),
        platform: 'win32',
        native_removal_instructions: 'To uninstall, go to Windows Settings → Apps → Installed apps.'
      }),
      run,
      openAppsSettings
    }
  })
  render(<UninstallSection />)
  expect(await screen.findByText(/Installed apps/)).toBeTruthy()
  expect(screen.getByText(/\/test\/home/)).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'Open Apps settings' }))
  expect(openAppsSettings).toHaveBeenCalledOnce()
  expect(run).not.toHaveBeenCalled()
  expect(screen.queryByRole('button', { name: /Uninstall/ })).toBeNull()
})

it('files the danger zone on the redesign card', async (): Promise<void> => {
  $shellChoice.set(true)
  vi.stubGlobal('hermesDesktop', {
    uninstall: { summary: async (): Promise<DesktopUninstallSummary> => summary(true), run: vi.fn() }
  })
  const { container } = render(<UninstallSection />)

  expect(await screen.findByText(en.settings.uninstallSection.uninstallHermes)).toBeTruthy()
  expect(container.querySelector('.global-settings-card')?.textContent).toContain(
    en.settings.uninstallSection.uninstallHermes
  )
})

it('keeps classic’s max-width panel without a settings card', async (): Promise<void> => {
  $shellChoice.set(false)
  vi.stubGlobal('hermesDesktop', {
    uninstall: { summary: async (): Promise<DesktopUninstallSummary> => summary(true), run: vi.fn() }
  })
  const { container } = render(<UninstallSection />)

  expect(await screen.findByText(en.settings.uninstallSection.uninstallHermes)).toBeTruthy()
  expect(container.querySelector('.global-settings-card')).toBeNull()
  const panel = container.querySelector('.max-w-2xl')
  expect(panel).toBeTruthy()
  expect(panel?.textContent).toContain(en.settings.uninstallSection.dangerZone)
})
