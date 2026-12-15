import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $stagedSideQuestions, stageSideQuestion } from '@/store/side-question-stage'

import { ComposerSurfaceProvider } from './scope'
import { SideQuestionCard } from './side-question-card'

const submits = vi.hoisted(() => [] as { text: string; surfaceId: null | string | undefined }[])

vi.mock('./focus', () => ({
  requestComposerSubmit: (text: string, opts: { surfaceId?: null | string } = {}) => {
    submits.push({ text, surfaceId: opts.surfaceId })

    return true
  }
}))

const STAGED = {
  surfaceId: 'pane-a',
  sessionId: 'chat-a',
  messageId: 'm1',
  role: 'assistant' as const,
  turnPrompt: 'Why two tides?',
  excerpt: 'The moon pulls the sea. The sun helps a little.',
  truncated: false
}

function Pane({ sessionId, surfaceId = 'pane-a' }: { sessionId: string; surfaceId?: string }) {
  return (
    <I18nProvider configClient={null} initialLocale="en">
      <ComposerSurfaceProvider value={surfaceId}>
        <SideQuestionCard sessionId={sessionId} />
      </ComposerSurfaceProvider>
    </I18nProvider>
  )
}

const card = () => document.querySelector('[data-slot="composer-side-question"]')

afterEach(() => {
  cleanup()
  $stagedSideQuestions.set({})
  submits.length = 0
})

describe('SideQuestionCard', () => {
  it('asks /btw about the excerpt only in the pane and chat it was staged in', () => {
    stageSideQuestion(STAGED)
    render(
      <>
        <Pane sessionId="chat-a" />
        <Pane sessionId="chat-a" surfaceId="pane-b" />
      </>
    )

    expect(document.querySelectorAll('[data-slot="composer-side-question"]')).toHaveLength(1)
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'what does this mean?' } })
    fireEvent.submit(card()!)

    expect(submits).toHaveLength(1)
    expect(submits[0].surfaceId).toBe('pane-a')
    expect(submits[0].text.startsWith('/btw what does this mean?')).toBe(true)
    expect(submits[0].text).toContain('> The moon pulls the sea. The sun helps a little.')
    expect(card()).toBeNull()
  })

  it('hides the card and refuses Ask once the tile switches to another chat', () => {
    stageSideQuestion(STAGED)
    const { rerender } = render(<Pane sessionId="chat-a" />)
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'stale?' } })
    const form = card()!

    // Same tile, now showing another chat: the staged excerpt must not follow it.
    act(() => rerender(<Pane sessionId="chat-b" />))

    expect(card()).toBeNull()
    fireEvent.submit(form)
    expect(submits).toHaveLength(0)
    expect($stagedSideQuestions.get()['pane-a']?.sessionId).toBe('chat-a')

    // Back to the original chat: the staged question is still there for it.
    act(() => rerender(<Pane sessionId="chat-a" />))
    expect(card()).not.toBeNull()
  })
})
