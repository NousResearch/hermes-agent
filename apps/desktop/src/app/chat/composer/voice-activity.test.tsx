import { cleanup, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it } from 'vitest'

import { I18nProvider } from '@/i18n'

import { VoiceActivity } from './voice-activity'

afterEach(cleanup)

describe('VoiceActivity accessibility', () => {
  it('keeps the dictation timer visible without announcing every tick', () => {
    render(
      <I18nProvider configClient={null} initialLocale="en">
        <VoiceActivity state={{ elapsedSeconds: 65, levelStore: atom(0.5), status: 'recording' }} />
      </I18nProvider>
    )

    const status = screen.getByRole('status')
    const timer = screen.getByText('1:05')

    expect(status.getAttribute('aria-live')).toBe('polite')
    expect(status.textContent).toContain('Dictating')
    expect(status.textContent).toContain('1:05')
    expect(timer.getAttribute('aria-hidden')).toBe('true')
  })
})

describe('VoiceActivity live dictation preview', () => {
  it('wraps the partial to four lines and follows the newest words', () => {
    // jsdom has no layout: give the box a height so the scroll assertion means
    // something. The component scrolls to scrollHeight on every partial change.
    Object.defineProperty(HTMLElement.prototype, 'scrollHeight', {
      configurable: true,
      get: () => 96
    })

    try {
      const levelStore = atom(0.5)
      const first = 'The council packet still needs the finance numbers before Thursday'
      const second = `${first} and Sara should confirm the altar guild schedule`

      const { rerender } = render(
        <I18nProvider configClient={null} initialLocale="en">
          <VoiceActivity state={{ elapsedSeconds: 12, levelStore, partial: first, status: 'recording' }} />
        </I18nProvider>
      )

      const preview = screen.getByTestId('voice-partial')

      // Wrapped, not clipped: the old single line truncated the END, hiding the
      // words just spoken.
      expect(preview.className).toContain('whitespace-pre-wrap')
      expect(preview.className).toContain('overflow-y-auto')
      expect(preview.className).toContain('max-h-16')
      expect(preview.textContent).toBe(first)
      expect(preview.scrollTop).toBe(96)

      rerender(
        <I18nProvider configClient={null} initialLocale="en">
          <VoiceActivity state={{ elapsedSeconds: 18, levelStore, partial: second, status: 'recording' }} />
        </I18nProvider>
      )

      expect(preview.textContent).toBe(second)
      expect(preview.scrollTop).toBe(96)
    } finally {
      delete (HTMLElement.prototype as unknown as { scrollHeight?: number }).scrollHeight
    }
  })

  it('stays a compact single row with no partial yet', () => {
    render(
      <I18nProvider configClient={null} initialLocale="en">
        <VoiceActivity state={{ elapsedSeconds: 3, levelStore: atom(0), status: 'transcribing' }} />
      </I18nProvider>
    )

    expect(screen.queryByTestId('voice-partial')).toBeNull()
    expect(screen.getByRole('status').textContent).toContain('Transcribing')
  })
})
