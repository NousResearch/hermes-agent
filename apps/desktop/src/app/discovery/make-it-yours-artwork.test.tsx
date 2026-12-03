import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { BUNDLED_LOCALES, type BundledLocale, I18nProvider } from '@/i18n'
import { setRuntimeI18nLocale } from '@/i18n/runtime'
import { ThemeProvider } from '@/themes/context'

import { $artworkChoice, ARTWORK_CHOICE_KEY, NO_ARTWORK, setArtworkShown } from '../redesign/artwork'

import { firstTimeCopy } from './first-time-copy'
import { MakeItYours } from './make-it-yours'

const noBackground: Record<BundledLocale, string> = {
  en: 'No background',
  fr: 'Sans arrière-plan',
  de: 'Kein Hintergrund',
  es: 'Sin fondo',
  ja: '背景なし',
  zh: '无背景',
  'zh-hant': '無背景',
  ru: 'Без фона',
  ar: 'بدون خلفية'
}

const initialArtwork = $artworkChoice.get()

beforeEach(() => {
  setArtworkShown(true)
})

afterEach(() => {
  cleanup()
  $artworkChoice.set(initialArtwork)
  setRuntimeI18nLocale('en')
})

describe('the shared Make it yours artwork picker', () => {
  it.each(BUNDLED_LOCALES)('localizes the visible and accessible no-background choice in %s', locale => {
    const renderPicker = () =>
      render(
        <I18nProvider configClient={null} initialLocale={locale}>
          <ThemeProvider>
            <MakeItYours />
          </ThemeProvider>
        </I18nProvider>
      )

    const view = renderPicker()
    const artworks = screen.getByRole('group', { name: firstTimeCopy(locale).splash.theme.artwork.title })
    const radio = within(artworks).getByRole('radio', { name: noBackground[locale] }) as HTMLInputElement
    const tile = radio.closest('label')!
    expect(tile.querySelector('.discovery-artwork-none-label')?.textContent).toBe(noBackground[locale])
    expect(radio.checked).toBe(false)
    fireEvent.click(radio)
    expect(radio.checked).toBe(true)
    expect($artworkChoice.get()).toBe(NO_ARTWORK)
    expect(localStorage.getItem(ARTWORK_CHOICE_KEY)).toBe(NO_ARTWORK)
    view.unmount()

    renderPicker()
    expect((screen.getByRole('radio', { name: noBackground[locale] }) as HTMLInputElement).checked).toBe(true)
  })
})
