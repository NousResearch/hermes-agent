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

describe('VoiceActivity live partial', () => {
  it('renders the partial in a scrollable tail, not an ellipsized line', () => {
    render(
      <I18nProvider configClient={null} initialLocale="en">
        <VoiceActivity state={{ elapsedSeconds: 4, levelStore: atom(0), partial: 'Guten Morgen, ich wollte kurz nachfragen', status: 'recording' }} />
      </I18nProvider>
    )

    // One line that follows the dictation: the partial sits in a horizontally
    // scrollable container the component pins to its tail, so the newest words
    // stay in view. `truncate` froze the first line's worth and hid exactly the
    // words being recognized.
    const tail = screen.getByRole('status').querySelector('div.overflow-x-auto')
    expect(tail).not.toBeNull()
    const text = tail?.querySelector('span')
    expect(text?.textContent).toBe('Guten Morgen, ich wollte kurz nachfragen')
    expect(text?.className).toContain('whitespace-nowrap')
    expect(text?.className).not.toContain('truncate')
  })

  it('keeps the pre-partial status title in the same scrollable tail', () => {
    render(
      <I18nProvider configClient={null} initialLocale="en">
        <VoiceActivity state={{ elapsedSeconds: 4, levelStore: atom(0), status: 'recording' }} />
      </I18nProvider>
    )

    const tail = screen.getByRole('status').querySelector('div.overflow-x-auto')
    expect(tail).not.toBeNull()
    expect(tail?.querySelector('span')?.className).not.toContain('truncate')
  })
})
