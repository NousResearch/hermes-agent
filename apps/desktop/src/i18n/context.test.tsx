import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { HermesConfigRecord } from '@/hermes'

import { TRANSLATIONS } from './catalog'
import { type I18nConfigClient, I18nProvider, LOCALE_HINT_STORAGE_KEY, useI18n, useI18nConfigStatus } from './context'
import { registerAppLocale } from './registry'
import { $requestedLocale } from './runtime'
import type { Locale } from './types'

function LanguageProbe({ target = 'zh' }: { target?: Locale }) {
  const { isSavingLocale, locale, saveError, setLocale, t } = useI18n()
  const { isLoadingConfig } = useI18nConfigStatus()

  return (
    <div>
      <p data-testid="locale">{locale}</p>
      <p data-testid="label">{t.language.label}</p>
      <p data-testid="save">{t.common.save}</p>
      <p data-testid="loading">{String(isLoadingConfig)}</p>
      <p data-testid="saving">{String(isSavingLocale)}</p>
      <p data-testid="save-error">{saveError?.message ?? ''}</p>
      <button onClick={() => void setLocale(target).catch(() => undefined)} type="button">
        switch
      </button>
    </div>
  )
}

describe('I18nProvider', () => {
  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
    window.localStorage.removeItem(LOCALE_HINT_STORAGE_KEY)
  })

  it('defaults to English without a config client', () => {
    render(
      <I18nProvider configClient={null}>
        <LanguageProbe />
      </I18nProvider>
    )

    expect(screen.getByTestId('locale').textContent).toBe('en')
    expect(screen.getByTestId('label').textContent).toBe('Language')
  })

  it('normalizes an initial locale alias and switches translations', async () => {
    render(
      <I18nProvider configClient={null} initialLocale="zh-CN">
        <LanguageProbe target="en" />
      </I18nProvider>
    )

    expect(screen.getByTestId('locale').textContent).toBe('zh')
    expect(screen.getByTestId('label').textContent).toBe('语言')

    fireEvent.click(screen.getByRole('button', { name: 'switch' }))

    await waitFor(() => expect(screen.getByTestId('locale').textContent).toBe('en'))
    expect(screen.getByTestId('label').textContent).toBe('Language')
  })

  it('loads the initial locale from display.language config', async () => {
    const configClient: I18nConfigClient = {
      getConfig: vi.fn().mockResolvedValue({ display: { language: 'zh-Hans' } }),
      saveConfig: vi.fn()
    }

    render(
      <I18nProvider configClient={configClient}>
        <LanguageProbe />
      </I18nProvider>
    )

    await waitFor(() => expect(screen.getByTestId('loading').textContent).toBe('false'))

    expect(screen.getByTestId('locale').textContent).toBe('zh')
    expect(screen.getByTestId('label').textContent).toBe('语言')
    expect(configClient.saveConfig).not.toHaveBeenCalled()
  })

  it.each([
    ['fr', 'fr'],
    ['de-DE', 'de'],
    ['es', 'es']
  ] as const)('loads display.language=%s and renders the %s catalog', async (configured, locale) => {
    const configClient: I18nConfigClient = {
      getConfig: vi.fn().mockResolvedValue({ display: { language: configured } }),
      saveConfig: vi.fn()
    }

    render(
      <I18nProvider configClient={configClient}>
        <LanguageProbe />
      </I18nProvider>
    )

    await waitFor(() => expect(screen.getByTestId('loading').textContent).toBe('false'))

    expect(screen.getByTestId('locale').textContent).toBe(locale)
    expect(screen.getByTestId('label').textContent).toBe(TRANSLATIONS[locale].language.label)
    expect(screen.getByTestId('label').textContent).not.toBe(TRANSLATIONS.en.language.label)
    expect(screen.getByTestId('save').textContent).not.toBe(TRANSLATIONS.en.common.save)
    expect(configClient.saveConfig).not.toHaveBeenCalled()
  })

  it('keeps English usable when config loading fails', async () => {
    const configClient: I18nConfigClient = {
      getConfig: vi.fn().mockRejectedValue(new Error('config unavailable')),
      saveConfig: vi.fn()
    }

    render(
      <I18nProvider configClient={configClient} initialLocale="zh">
        <LanguageProbe />
      </I18nProvider>
    )

    await waitFor(() => expect(screen.getByTestId('loading').textContent).toBe('false'))

    expect(screen.getByTestId('locale').textContent).toBe('en')
    expect(screen.getByTestId('label').textContent).toBe('Language')
    expect(configClient.saveConfig).not.toHaveBeenCalled()
  })

  it('does not overwrite unsupported configured languages', async () => {
    const configClient: I18nConfigClient = {
      getConfig: vi.fn().mockResolvedValue({ display: { language: 'it' } }),
      saveConfig: vi.fn()
    }

    render(
      <I18nProvider configClient={configClient} initialLocale="zh">
        <LanguageProbe />
      </I18nProvider>
    )

    await waitFor(() => expect(screen.getByTestId('loading').textContent).toBe('false'))

    expect(screen.getByTestId('locale').textContent).toBe('en')
    expect(screen.getByTestId('label').textContent).toBe('Language')
    expect(configClient.saveConfig).not.toHaveBeenCalled()
    // …but remembers the ask so a backend pack for it can be fetched.
    expect($requestedLocale.get()).toBe('it')
  })

  it('promotes a saved pack-only language once its pack registers, then drops back when it is removed', async () => {
    const configClient: I18nConfigClient = {
      getConfig: vi.fn().mockResolvedValue({ display: { language: 'pl' } }),
      saveConfig: vi.fn()
    }

    render(
      <I18nProvider configClient={configClient}>
        <LanguageProbe />
      </I18nProvider>
    )

    await waitFor(() => expect(screen.getByTestId('loading').textContent).toBe('false'))
    expect(screen.getByTestId('locale').textContent).toBe('en')

    const dispose = registerAppLocale(
      'pl',
      { endonym: 'Polski', translations: { language: { label: 'Język' } } },
      'backend'
    )

    try {
      await waitFor(() => expect(screen.getByTestId('locale').textContent).toBe('pl'))
      expect(screen.getByTestId('label').textContent).toBe('Język')
      // Unregistered keys fall back to English, never to the raw key.
      expect(screen.getByTestId('save').textContent).toBe(TRANSLATIONS.en.common.save)
      // The provider writes <html lang> in a passive effect after the render
      // commits, so it can trail the rendered locale under load.
      await waitFor(() => expect(document.documentElement.lang).toBe('pl'))
      expect(configClient.saveConfig).not.toHaveBeenCalled()
    } finally {
      dispose()
    }

    // The pack is gone (profile switch): strings fall back to English while the
    // chosen id stays put for the next sync.
    await waitFor(() => expect(screen.getByTestId('label').textContent).toBe('Language'))
    expect(screen.getByTestId('locale').textContent).toBe('pl')
  })

  it('mirrors a registered language’s direction onto the document', async () => {
    const dispose = registerAppLocale('he', { endonym: 'עברית', rtl: true }, 'plugin:hermes-lang-he')

    try {
      render(
        <I18nProvider configClient={null} initialLocale="he">
          <LanguageProbe />
        </I18nProvider>
      )

      expect(screen.getByTestId('locale').textContent).toBe('he')
      expect(document.documentElement.dir).toBe('rtl')
    } finally {
      dispose()
    }
  })

  it('reads latest config before saving language and preserves unrelated values', async () => {
    const saveConfig = vi.fn().mockResolvedValue({ ok: true })

    const latestConfig: HermesConfigRecord = {
      display: { language: 'en', skin: 'slate' },
      terminal: { cwd: '/new' }
    }

    const configClient: I18nConfigClient = {
      getConfig: vi
        .fn()
        .mockResolvedValueOnce({ display: { language: 'en', skin: 'mono' }, terminal: { cwd: '/old' } })
        .mockResolvedValueOnce(latestConfig),
      saveConfig
    }

    render(
      <I18nProvider configClient={configClient}>
        <LanguageProbe />
      </I18nProvider>
    )

    await waitFor(() => expect(screen.getByTestId('loading').textContent).toBe('false'))
    fireEvent.click(screen.getByRole('button', { name: 'switch' }))

    await waitFor(() => expect(saveConfig).toHaveBeenCalledTimes(1))
    expect(saveConfig).toHaveBeenCalledWith({
      display: { language: 'zh', skin: 'slate' },
      terminal: { cwd: '/new' }
    })
  })

  it('applies RTL direction for Arabic and restores LTR on switch back', async () => {
    render(
      <I18nProvider configClient={null} initialLocale="ar">
        <LanguageProbe target="en" />
      </I18nProvider>
    )

    expect(screen.getByTestId('locale').textContent).toBe('ar')
    expect(document.documentElement.dir).toBe('rtl')
    expect(document.documentElement.lang).toBe('ar')

    fireEvent.click(screen.getByRole('button', { name: 'switch' }))

    await waitFor(() => expect(screen.getByTestId('locale').textContent).toBe('en'))
    expect(document.documentElement.dir).toBe('ltr')
    expect(document.documentElement.lang).toBe('en')
  })

  it('rolls back the visible locale when saving fails', async () => {
    const configClient: I18nConfigClient = {
      getConfig: vi.fn().mockResolvedValue({ display: { language: 'en' } }),
      saveConfig: vi.fn().mockRejectedValue(new Error('save failed'))
    }

    render(
      <I18nProvider configClient={configClient}>
        <LanguageProbe />
      </I18nProvider>
    )

    await waitFor(() => expect(screen.getByTestId('loading').textContent).toBe('false'))
    fireEvent.click(screen.getByRole('button', { name: 'switch' }))

    await waitFor(() => expect(screen.getByTestId('save-error').textContent).toBe('save failed'))

    expect(screen.getByTestId('locale').textContent).toBe('en')
    expect(screen.getByTestId('label').textContent).toBe('Language')
  })

  it('retries a transient config failure and applies the persisted locale', async () => {
    const getConfig = vi
      .fn()
      .mockRejectedValueOnce(new Error('backend not ready yet'))
      .mockResolvedValueOnce({ display: { language: 'zh-Hans' } })

    const configClient: I18nConfigClient = {
      getConfig,
      saveConfig: vi.fn()
    }

    vi.useFakeTimers()

    render(
      <I18nProvider configClient={configClient}>
        <LanguageProbe />
      </I18nProvider>
    )

    // First attempt fails → settles on English (permanent-failure contract).
    await act(async () => {})
    expect(screen.getByTestId('loading').textContent).toBe('false')
    expect(screen.getByTestId('locale').textContent).toBe('en')

    // The bounded retry succeeds and applies the persisted language.
    await act(async () => {
      vi.advanceTimersByTime(3_000)
    })
    expect(screen.getByTestId('locale').textContent).toBe('zh')
    expect(getConfig).toHaveBeenCalledTimes(2)

    vi.useRealTimers()
  })

  it('stops retrying after the bounded retry budget is exhausted', async () => {
    vi.useFakeTimers()
    const getConfig = vi.fn().mockRejectedValue(new Error('backend unavailable'))

    const configClient: I18nConfigClient = {
      getConfig,
      saveConfig: vi.fn()
    }

    render(
      <I18nProvider configClient={configClient} initialLocale="zh">
        <LanguageProbe />
      </I18nProvider>
    )

    // Flush the initial attempt: it fails and settles on English.
    await act(async () => {})
    expect(screen.getByTestId('locale').textContent).toBe('en')
    expect(getConfig).toHaveBeenCalledTimes(1)

    // Budget is 10 retries at 3s each; run the whole budget to completion.
    for (let i = 0; i < 10; i++) {
      await act(async () => {
        vi.advanceTimersByTime(3_000)
      })
    }

    expect(getConfig).toHaveBeenCalledTimes(11)

    // No timer is left after the budget is spent — nothing fires later.
    await act(async () => {
      vi.advanceTimersByTime(30_000)
    })
    expect(getConfig).toHaveBeenCalledTimes(11)

    vi.useRealTimers()
  })

  it('stops retrying once the provider unmounts mid-retry', async () => {
    vi.useFakeTimers()
    const getConfig = vi.fn().mockRejectedValue(new Error('backend not ready yet'))

    const view = render(
      <I18nProvider configClient={{ getConfig, saveConfig: vi.fn() }}>
        <LanguageProbe />
      </I18nProvider>
    )

    await act(async () => {})
    expect(getConfig).toHaveBeenCalledTimes(1)

    // A retry is now scheduled; unmounting must cancel it, not keep polling a
    // backend nobody is listening for.
    view.unmount()

    await act(async () => {
      vi.advanceTimersByTime(60_000)
    })
    expect(getConfig).toHaveBeenCalledTimes(1)

    vi.useRealTimers()
  })

  it('a late startup read never overrides a language the user picked mid-retry', async () => {
    vi.useFakeTimers()

    const getConfig = vi
      .fn()
      .mockRejectedValueOnce(new Error('backend not ready yet'))
      .mockResolvedValue({ display: { language: 'en' } })

    const configClient: I18nConfigClient = {
      getConfig,
      saveConfig: vi.fn().mockResolvedValue({ ok: true })
    }

    render(
      <I18nProvider configClient={configClient}>
        <LanguageProbe target="ja" />
      </I18nProvider>
    )

    await act(async () => {})
    expect(screen.getByTestId('locale').textContent).toBe('en')

    // User picks Japanese while the startup retry is still pending.
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'switch' }))
    })
    expect(screen.getByTestId('locale').textContent).toBe('ja')

    // The retry resolves with the stale on-disk value; the explicit pick wins.
    await act(async () => {
      vi.advanceTimersByTime(3_000)
    })
    expect(screen.getByTestId('locale').textContent).toBe('ja')

    vi.useRealTimers()
  })

  it('paints the stored locale hint before config resolves', async () => {
    window.localStorage.setItem(LOCALE_HINT_STORAGE_KEY, 'zh')

    let resolveConfig: (config: HermesConfigRecord) => void = () => {}

    const configClient: I18nConfigClient = {
      getConfig: vi.fn().mockImplementation(
        () => new Promise<HermesConfigRecord>(resolve => (resolveConfig = resolve))
      ),
      saveConfig: vi.fn()
    }

    render(
      <I18nProvider configClient={configClient}>
        <LanguageProbe />
      </I18nProvider>
    )

    // The config read is still in flight — the first paint is already Chinese.
    expect(screen.getByTestId('locale').textContent).toBe('zh')
    expect(screen.getByTestId('label').textContent).toBe('语言')
    expect(screen.getByTestId('loading').textContent).toBe('true')

    resolveConfig({ display: { language: 'en' } })
    await waitFor(() => expect(screen.getByTestId('locale').textContent).toBe('en'))
  })

  it('falls back to the browser language when no hint is stored', () => {
    vi.spyOn(window.navigator, 'language', 'get').mockReturnValue('zh-CN')

    render(
      <I18nProvider configClient={null}>
        <LanguageProbe />
      </I18nProvider>
    )

    expect(screen.getByTestId('locale').textContent).toBe('zh')
    expect(screen.getByTestId('label').textContent).toBe('语言')
  })

  it('ignores a corrupt hint and falls back to the browser language', () => {
    window.localStorage.setItem(LOCALE_HINT_STORAGE_KEY, 'not-a-locale')
    vi.spyOn(window.navigator, 'language', 'get').mockReturnValue('de-DE')

    render(
      <I18nProvider configClient={null}>
        <LanguageProbe />
      </I18nProvider>
    )

    expect(screen.getByTestId('locale').textContent).toBe('de')
    expect(window.localStorage.getItem(LOCALE_HINT_STORAGE_KEY)).toBe('not-a-locale')
  })

  it('keeps an explicit initialLocale prop ahead of the stored hint', () => {
    window.localStorage.setItem(LOCALE_HINT_STORAGE_KEY, 'zh')

    render(
      <I18nProvider configClient={null} initialLocale="de">
        <LanguageProbe />
      </I18nProvider>
    )

    expect(screen.getByTestId('locale').textContent).toBe('de')
  })

  it('stores the applied locale hint when config supplies the language', async () => {
    const configClient: I18nConfigClient = {
      getConfig: vi.fn().mockResolvedValue({ display: { language: 'zh-Hans' } }),
      saveConfig: vi.fn()
    }

    render(
      <I18nProvider configClient={configClient}>
        <LanguageProbe />
      </I18nProvider>
    )

    await waitFor(() => expect(screen.getByTestId('loading').textContent).toBe('false'))

    expect(screen.getByTestId('locale').textContent).toBe('zh')
    expect(window.localStorage.getItem(LOCALE_HINT_STORAGE_KEY)).toBe('zh')
  })

  it('stores the locale hint only after a pick persists', async () => {
    const configClient: I18nConfigClient = {
      getConfig: vi.fn().mockResolvedValue({ display: { language: 'en' } }),
      saveConfig: vi.fn().mockRejectedValue(new Error('save failed'))
    }

    render(
      <I18nProvider configClient={configClient}>
        <LanguageProbe />
      </I18nProvider>
    )

    await waitFor(() => expect(screen.getByTestId('loading').textContent).toBe('false'))

    fireEvent.click(screen.getByRole('button', { name: 'switch' }))
    await waitFor(() => expect(screen.getByTestId('locale').textContent).toBe('en'))

    // The pick rolled back — the hint still holds the config-applied locale,
    // not the 'zh' the failed pick would have written.
    expect(window.localStorage.getItem(LOCALE_HINT_STORAGE_KEY)).toBe('en')
  })

  it('does not store a hint for an OS-inferred locale', async () => {
    const originalDesktop = window.hermesDesktop

    window.hermesDesktop = {
      getMachineProfile: vi.fn().mockResolvedValue({ locale: 'zh-CN' })
    } as unknown as typeof window.hermesDesktop

    const configClient: I18nConfigClient = {
      getConfig: vi.fn().mockResolvedValue({}),
      saveConfig: vi.fn()
    }

    try {
      render(
        <I18nProvider configClient={configClient}>
          <LanguageProbe />
        </I18nProvider>
      )

      await waitFor(() => expect(screen.getByTestId('loading').textContent).toBe('false'))

      expect(screen.getByTestId('locale').textContent).toBe('zh')
      // Inference stays unsaved so OS language changes apply on the next boot.
      expect(window.localStorage.getItem(LOCALE_HINT_STORAGE_KEY)).toBeNull()
    } finally {
      window.hermesDesktop = originalDesktop
    }
  })
})
