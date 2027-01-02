// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react'
import { useState } from 'react'
import type { ReactNode } from 'react'
import { afterEach, describe, expect, it } from 'vitest'

import { I18nProvider } from '@/i18n'
import type { ComposerAttachment } from '@/store/composer'

import { usePortalAnnouncements } from './use-portal-announcements'

interface Props {
  agentName?: string
  attachments?: ComposerAttachment[]
  busy?: boolean
  conversationActive?: boolean
  conversationMuted?: boolean
  conversationStatus?: 'idle' | 'listening' | 'speaking'
  getDraftLength?: () => number
  transcribingDraftLength?: number
  voiceStatus?: 'idle' | 'recording' | 'transcribing'
}

function Probe(props: Props) {
  const [message, setMessage] = useState('')

  usePortalAnnouncements({
    agentName: 'Hermes',
    announce: setMessage,
    attachments: [],
    busy: false,
    conversationActive: false,
    conversationMuted: false,
    conversationStatus: 'idle',
    getDraftLength: () => 0,
    transcribingDraftLength: -1,
    voiceStatus: 'idle',
    ...props
  })

  return (
    <div aria-live="polite" role="status">
      {message}
    </div>
  )
}

function wrapper({ children }: { children: ReactNode }) {
  return (
    <I18nProvider configClient={null} initialLocale="en">
      {children}
    </I18nProvider>
  )
}

function mount(props: Props = {}) {
  return render(<Probe {...props} />, { wrapper })
}

const lastAnnouncement = () => screen.getByRole('status').textContent

afterEach(cleanup)

describe('usePortalAnnouncements', () => {
  it('announces dictation start, and the transcript only when it actually landed', () => {
    let draft = ''
    const getDraftLength = () => draft.length
    const view = mount({ getDraftLength })

    expect(screen.getByRole('status').textContent).toBe('')

    // idle → recording: start is announced.
    let status = view.container.querySelector('[role="status"]')
    view.rerender(<Probe getDraftLength={getDraftLength} voiceStatus="recording" />)
    status = view.container.querySelector('[role="status"]')
    expect(status?.textContent).toBe('Dictation started')

    // recording → transcribing → idle with a longer draft: the text landed.
    view.rerender(
      <Probe getDraftLength={getDraftLength} transcribingDraftLength={draft.length} voiceStatus="transcribing" />
    )
    draft = 'hello'
    view.rerender(<Probe getDraftLength={getDraftLength} transcribingDraftLength={-1} voiceStatus="idle" />)
    expect(lastAnnouncement()).toBe('Dictation added to your message')
  })

  it('never says "Dictation added" for an empty, failed or canceled take', () => {
    let draft = ''
    const getDraftLength = () => draft.length
    const view = mount({ getDraftLength, transcribingDraftLength: 0, voiceStatus: 'transcribing' })

    // Typing or a debounced composer flush during transcribing updates the baseline without
    // falsely attributing that text to a failed/empty transcription when returning to idle.
    draft = 'typed while waiting'
    view.rerender(
      <Probe getDraftLength={getDraftLength} transcribingDraftLength={draft.length} voiceStatus="transcribing" />
    )
    view.rerender(<Probe getDraftLength={getDraftLength} transcribingDraftLength={-1} voiceStatus="idle" />)

    expect(lastAnnouncement()).toBe('')
  })

  it('announces mute, unmute and the return from speaking to listening', () => {
    const view = mount()

    view.rerender(<Probe conversationActive />)
    expect(lastAnnouncement()).toBe('Hermes is listening')

    view.rerender(<Probe conversationActive conversationMuted conversationStatus="listening" />)
    expect(lastAnnouncement()).toBe('Your microphone is muted')

    view.rerender(<Probe conversationActive conversationMuted={false} conversationStatus="listening" />)
    expect(lastAnnouncement()).toBe('Hermes is listening')

    view.rerender(<Probe conversationActive conversationMuted={false} conversationStatus="speaking" />)
    expect(lastAnnouncement()).toBe('Hermes is talking')

    view.rerender(<Probe conversationActive conversationMuted={false} conversationStatus="listening" />)
    expect(lastAnnouncement()).toBe('Hermes is listening')
  })

  it('announces the end of a voice conversation', () => {
    const view = mount({ conversationActive: true })
    view.rerender(<Probe conversationActive={false} />)

    expect(lastAnnouncement()).toBe('Voice conversation ended')
  })

  it('announces a file by its name, not its whole path', () => {
    const view = mount()
    view.rerender(<Probe attachments={[{ id: '1', kind: 'file', label: '/Users/me/notes.txt' }]} />)

    expect(lastAnnouncement()).toBe('notes.txt added')
  })
})
