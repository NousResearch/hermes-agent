// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { I18nProvider } from '@/i18n'
import type { VoiceLiveStatus } from '@/lib/voice-live'
import { $voiceLiveStatus } from '@/store/voice-live'

import { CallKindStatus } from './portal-voice-options-menu'

const engine = (available: boolean) => ({ available, model: '', reason: null, source: null, voice: '' })

const status = (mode: VoiceLiveStatus['mode'], available: boolean): VoiceLiveStatus => ({
  available,
  engines: { 'gpt-live': engine(available) },
  greeting: false,
  mode,
  model: '',
  reason: null,
  selected: 'auto',
  voice: ''
})

function renderNote() {
  render(
    <I18nProvider configClient={null} initialLocale="en">
      <CallKindStatus />
    </I18nProvider>
  )
}

afterEach(() => {
  cleanup()
  $voiceLiveStatus.set(null)
})

describe('CallKindStatus (voice options tray)', () => {
  it('says calls use Voice Chat and what live voice needs when no live engine is ready', () => {
    $voiceLiveStatus.set(status('chained', false))
    renderNote()

    const note = screen.getByTestId('voice-call-kind')
    expect(note.textContent).toContain('Calls use Voice Chat (not live)')
    expect(note.textContent).toContain('Live voice needs a Nous account with paid access, a ChatGPT sign-in, or an OpenAI, xAI or Gemini key')
  })

  it('names the live engine the call button starts', () => {
    $voiceLiveStatus.set(status('gpt-live', true))
    renderNote()

    expect(screen.getByTestId('voice-call-kind').textContent).toBe('Calls use live voice (GPT-Live)')
  })

  it('reports Voice Chat for a pinned live engine that is not ready (the call falls back)', () => {
    $voiceLiveStatus.set(status('gpt-live', false))
    renderNote()

    expect(screen.getByTestId('voice-call-kind').textContent).toContain('Calls use Voice Chat (not live)')
  })

  it('never recommends vendor billing or a fallback for an unavailable plugin', () => {
    $voiceLiveStatus.set({ ...status('plugin:studio', false), reason: 'Enable studio' })
    renderNote()
    expect(screen.getByTestId('voice-call-kind').textContent).toBe('Enable studio')
  })

  it('shows nothing until the backend has answered', () => {
    renderNote()

    expect(screen.queryByTestId('voice-call-kind')).toBeNull()
  })
})
