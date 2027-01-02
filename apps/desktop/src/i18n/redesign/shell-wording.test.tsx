import { act, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it } from 'vitest'

import { providePortalPresentation } from '@/store/shell-presentation'

import { TEST_CATALOGS } from '../catalogs.test-util'
import { I18nProvider, useI18n } from '../context'
import { registerAppLocale, resetAppLocaleRegistry, resolveTranslations } from '../registry'
import { setRuntimeI18nLocale, translateNow } from '../runtime'

const portal = atom(false)

afterEach(() => {
  portal.set(false)
  providePortalPresentation(atom(false))
  resetAppLocaleRegistry()
  setRuntimeI18nLocale('en')
})

describe('per-shell wording', () => {
  it('gives a translated locale its own wording and an untranslated key the English redesign', () => {
    expect(TEST_CATALOGS.ja.sidebar.sessions).toBe('セッション')
    expect(resolveTranslations('ja', 'redesign').sidebar.sessions).toBe('チャット')

    // A pack-only language starts from English, so it reads the English redesign.
    registerAppLocale('pl', { translations: { 'common.save': 'Zapisz' } })
    expect(resolveTranslations('pl', 'redesign').sidebar.sessions).toBe('Chats')
    expect(resolveTranslations('pl', 'classic').sidebar.sessions).toBe('Sessions')
  })

  it('lets a registered pack win over both shells', () => {
    registerAppLocale('en', { translations: { 'sidebar.sessions': 'Pack wording' } }, 'backend')

    expect(resolveTranslations('en', 'classic').sidebar.sessions).toBe('Pack wording')
    expect(resolveTranslations('en', 'redesign').sidebar.sessions).toBe('Pack wording')
    expect(resolveTranslations('en', 'redesign').sidebar.nav.artifacts).toBe('Library')
  })

  it('never says the real-profile switch copies the default browser: the user may have picked another', () => {
    for (const locale of Object.keys(TEST_CATALOGS) as (keyof typeof TEST_CATALOGS)[]) {
      for (const shell of ['classic', 'redesign'] as const) {
        const copy = resolveTranslations(locale, shell).settings.toolsets.browserRealProfile

        expect([copy.description, copy.enabledMessage, copy.prompt.body].join(' '), `${locale} ${shell}`).not.toMatch(
          /default|standardbrowser|standard-browser|predeterminado|par défaut|既定|默认|預設|по умолчанию|الافتراضي/i
        )
      }
    }
  })

  it('re-resolves the runtime translator when the shell flips', () => {
    providePortalPresentation(portal)

    expect(translateNow('sidebar.sessions')).toBe('Sessions')
    portal.set(true)
    expect(translateNow('sidebar.sessions')).toBe('Chats')
    expect(translateNow('profiles.count', 3)).toBe('3 agents')
    portal.set(false)
    expect(translateNow('sidebar.sessions')).toBe('Sessions')
  })

  it('re-renders hook consumers with the other wording without a reload', () => {
    providePortalPresentation(portal)

    function Label() {
      return <span>{useI18n().t.sidebar.nav.artifacts}</span>
    }

    render(
      <I18nProvider configClient={null} initialLocale="en">
        <Label />
      </I18nProvider>
    )

    expect(screen.getByText('Artifacts')).toBeTruthy()
    act(() => portal.set(true))
    expect(screen.getByText('Library')).toBeTruthy()
    act(() => portal.set(false))
    expect(screen.getByText('Artifacts')).toBeTruthy()
  })
})
