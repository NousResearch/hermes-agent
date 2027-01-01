import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { HermesConfigRecord } from '@/hermes'

// The setup file warms every catalog; these cases need the cold provider a real window boots with,
// so each one mounts its own module graph with the French chunks served by a gate the test holds.
const chunk = vi.hoisted(() => ({
  fail: false,
  gate: Promise.resolve() as Promise<void>,
  reads: 0
}))

beforeEach(() => {
  chunk.fail = false
  chunk.gate = Promise.resolve()
  chunk.reads = 0
})

afterEach(() => {
  cleanup()
  window.document.documentElement.lang = 'en'
})

async function mountCold(language: string) {
  vi.resetModules()
  vi.doMock('./fr', async importOriginal => {
    chunk.reads += 1
    await chunk.gate

    if (chunk.fail) {
      throw new Error('fr catalog chunk unavailable')
    }

    return importOriginal()
  })

  const { ProfileI18nProvider } = await import('./profile-provider')
  const { useI18n } = await import('./context')
  const { runtimeTranslations, subscribeRuntimeI18nLocale } = await import('./runtime')
  const { isBundledCatalogFailed } = await import('./catalog')
  const { $shellChoice } = await import('@/store/shell-variant')
  const { $gatewayState } = await import('@/store/session')

  let config: HermesConfigRecord = { display: { language } }

  Object.assign(window, {
    hermesDesktop: {
      api: vi.fn(async (request: { body?: { config: HermesConfigRecord }; method?: string }) => {
        if (request.method === 'PUT') {
          config = structuredClone(request.body!.config)

          return { ok: true }
        }

        return structuredClone(config)
      })
    }
  })

  function Probe() {
    const { locale, setLocale, t } = useI18n()

    return (
      <button data-locale={locale} onClick={() => void setLocale('fr')} type="button">
        {t.common.save}
      </button>
    )
  }

  render(
    <ProfileI18nProvider>
      <Probe />
    </ProfileI18nProvider>
  )

  const failed = () => waitFor(() => expect(isBundledCatalogFailed('fr')).toBe(true), { timeout: 4000 })
  const french = () =>
    waitFor(() => expect(screen.getByRole('button').textContent).toBe('Enregistrer'), { timeout: 4000 })

  return {
    $gatewayState,
    $shellChoice,
    failed,
    french,
    runtimeTranslations,
    savedLanguage: () => (config.display as { language?: string }).language,
    subscribeRuntimeI18nLocale
  }
}

it('switches the strings, the runtime copy and the document language together once the chunk lands', async () => {
  let release = () => {}

  chunk.gate = new Promise(resolve => {
    release = resolve
  })

  const app = await mountCold('en')
  const copyAtSwitch: string[] = []
  app.subscribeRuntimeI18nLocale(() => copyAtSwitch.push(app.runtimeTranslations().common.save))

  fireEvent.click(screen.getByRole('button'))
  await waitFor(() => expect(app.savedLanguage()).toBe('fr'))
  await waitFor(() => expect(chunk.reads).toBe(1))

  // Still wholly English: never French-tagged chrome with English words in it.
  expect(screen.getByRole('button').dataset.locale).toBe('en')
  expect(window.document.documentElement.lang).toBe('en')

  release()
  await app.french()
  await waitFor(() => expect(window.document.documentElement.lang).toBe('fr'))
  // Labels outside React (untitled tabs) read the copy exactly once, on this notification.
  expect(copyAtSwitch).toEqual(['Enregistrer'])
})

it.each([
  ['switching from the redesign to classic', true, false],
  ['switching from classic to the redesign', false, true]
])('asks again for a failed saved language after %s', async (_name, from, to) => {
  chunk.fail = true

  const app = await mountCold('fr')
  act(() => app.$shellChoice.set(from))
  await app.failed()
  expect(app.savedLanguage()).toBe('fr')

  chunk.fail = false
  act(() => app.$shellChoice.set(to))
  await app.french()
})

it('asks again for a failed saved language when the gateway reconnects', async () => {
  chunk.fail = true

  const app = await mountCold('fr')
  await app.failed()

  chunk.fail = false
  act(() => app.$gatewayState.set('open'))
  await app.french()
  expect(app.savedLanguage()).toBe('fr')
})
