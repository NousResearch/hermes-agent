import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { HermesConfigRecord } from '@/hermes'
import { type I18nConfigClient, I18nProvider, registerAppLocale } from '@/i18n'
import { $installableLocales } from '@/i18n/backend-packs'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'
import { registerLegacyLocale } from '@/test/legacy-locales'

import { LanguageSwitcher } from './language-switcher'

stubResizeObserver()
stubMenuDomApis()
describe('LanguageSwitcher', () => {
  afterEach(async () => {
    cleanup()
    $installableLocales.set(new Set())
    // Radix restores focus on the next task, before the jsdom realm is disposed.
    const { promise, resolve } = Promise.withResolvers<void>()
    setTimeout(resolve, 0)
    await promise
    vi.restoreAllMocks()
  })

  it('persists language changes through display.language config', async () => {
    // Japanese is listed once its pack is installed.
    const dispose = registerLegacyLocale('ja')
    const saveConfig = vi.fn().mockResolvedValue({ ok: true })
    const latestConfig: HermesConfigRecord = { display: { language: 'en', skin: 'slate' } }

    const configClient: I18nConfigClient = {
      getConfig: vi.fn().mockResolvedValue(latestConfig),
      saveConfig
    }

    try {
      render(
        <I18nProvider configClient={configClient}>
          <LanguageSwitcher />
        </I18nProvider>
      )

      await waitFor(() => {
        expect(screen.getByRole('button', { name: 'Switch language' }).hasAttribute('disabled')).toBe(false)
      })

      fireEvent.click(screen.getByRole('button', { name: 'Switch language' }))
      fireEvent.click(screen.getByRole('option', { name: /日本語/i }))

      await waitFor(() => expect(saveConfig).toHaveBeenCalledTimes(1))
      expect(saveConfig).toHaveBeenCalledWith({ display: { language: 'ja', skin: 'slate' } })
    } finally {
      dispose()
    }
  })

  it('installs the saved language when it is picked again while its pack is missing', async () => {
    // An existing German user after the packs left the app: `de` is saved, listed by the backend,
    // not installed, so the app paints English until the pick installs it.
    const dispose = registerAppLocale('de', { endonym: 'Deutsch' }, 'backend')
    $installableLocales.set(new Set(['de']))
    const ensureLocale = vi.fn().mockResolvedValue(undefined)
    const saveConfig = vi.fn().mockResolvedValue({ ok: true })
    const latestConfig: HermesConfigRecord = { display: { language: 'de' } }

    const configClient: I18nConfigClient = {
      getConfig: vi.fn().mockResolvedValue(latestConfig),
      saveConfig
    }

    try {
      render(
        <I18nProvider configClient={configClient} ensureLocale={ensureLocale}>
          <LanguageSwitcher />
        </I18nProvider>
      )

      await waitFor(() =>
        expect(screen.getByRole('button', { name: 'Switch language' }).textContent).toContain('Deutsch')
      )

      fireEvent.click(screen.getByRole('button', { name: 'Switch language' }))
      fireEvent.click(screen.getByRole('option', { name: /Deutsch/ }))

      await waitFor(() => expect(saveConfig).toHaveBeenCalledTimes(1))
      expect(ensureLocale).toHaveBeenCalledWith('de')
      expect(saveConfig).toHaveBeenCalledWith({ display: { language: 'de' } })
    } finally {
      dispose()
    }
  })

  it('lists a registered language by endonym, renders its pack, and writes its id to display.language', async () => {
    const dispose = registerAppLocale(
      'pl',
      { endonym: 'Polski', translations: { language: { switchTo: 'Zmień język' } } },
      'plugin:hermes-lang-pl'
    )

    const saveConfig = vi.fn().mockResolvedValue({ ok: true })
    const latestConfig: HermesConfigRecord = { display: { language: 'en' } }

    const configClient: I18nConfigClient = {
      getConfig: vi.fn().mockResolvedValue(latestConfig),
      saveConfig
    }

    try {
      render(
        <I18nProvider configClient={configClient}>
          <LanguageSwitcher />
        </I18nProvider>
      )

      await waitFor(() => {
        expect(screen.getByRole('button', { name: 'Switch language' }).hasAttribute('disabled')).toBe(false)
      })

      fireEvent.click(screen.getByRole('button', { name: 'Switch language' }))

      // Endonym only — no flag, and the option list is bundled ∪ registered.
      const options = screen.getAllByRole('option').map(option => option.textContent)
      expect(options.some(text => text?.includes('Polski'))).toBe(true)
      expect(options.some(text => text?.includes('English'))).toBe(true)

      fireEvent.click(screen.getByRole('option', { name: /Polski/ }))

      await waitFor(() => expect(saveConfig).toHaveBeenCalledTimes(1))
      expect(saveConfig).toHaveBeenCalledWith({ display: { language: 'pl' } })
      // The pack's strings paint: the trigger now carries the Polish label.
      await waitFor(() => expect(screen.getByRole('button', { name: 'Zmień język' })).toBeTruthy())
      expect(screen.getByRole('button', { name: 'Zmień język' }).textContent).toContain('Polski')
    } finally {
      dispose()
    }
  })

  it('re-lists when a language pack lands after first paint', async () => {
    render(
      <I18nProvider configClient={null}>
        <LanguageSwitcher />
      </I18nProvider>
    )

    fireEvent.click(screen.getByRole('button', { name: 'Switch language' }))
    expect(screen.queryByRole('option', { name: /Українська/ })).toBeNull()

    const dispose = registerAppLocale('uk', { endonym: 'Українська' }, 'backend')

    try {
      await waitFor(() => expect(screen.getByRole('option', { name: /Українська/ })).toBeTruthy())
    } finally {
      dispose()
    }
  })
})
