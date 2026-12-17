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
        <form>
          <SideQuestionCard sessionId={sessionId} />
        </form>
      </ComposerSurfaceProvider>
    </I18nProvider>
  )
}

const card = () => screen.queryByRole('form')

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

    expect(screen.getAllByRole('form')).toHaveLength(1)
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'what does this mean?' } })
    expect(card()!.tagName).not.toBe('FORM')
    fireEvent.click(screen.getByRole('button', { name: 'Ask' }))

    expect(submits).toHaveLength(1)
    expect(submits[0].surfaceId).toBe('pane-a')
    expect(submits[0].text.startsWith('/btw what does this mean?')).toBe(true)
    expect(submits[0].text).toContain('> The moon pulls the sea. The sun helps a little.')
    expect(card()).toBeNull()
  })

  it('handles Enter without submitting the surrounding composer or sending during IME composition', () => {
    stageSideQuestion(STAGED)
    render(<Pane sessionId="chat-a" />)
    const input = screen.getByRole('textbox')
    fireEvent.change(input, { target: { value: 'why?' } })
    fireEvent.keyDown(input, { key: 'Enter', isComposing: true })
    expect(submits).toHaveLength(0)
    expect(fireEvent.keyDown(input, { key: 'Enter' })).toBe(false)
    expect(submits).toHaveLength(1)
  })

  it('hides the card and refuses Ask once the tile switches to another chat', () => {
    stageSideQuestion(STAGED)
    const { rerender } = render(<Pane sessionId="chat-a" />)
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'stale?' } })
    const form = card()!

    // Same tile, now showing another chat: the staged excerpt must not follow it.
    act(() => rerender(<Pane sessionId="chat-b" />))

    expect(card()).toBeNull()
    fireEvent.click(form.querySelector('[data-slot="side-question-ask"]')!)
    expect(submits).toHaveLength(0)
    expect($stagedSideQuestions.get()['pane-a']?.sessionId).toBe('chat-a')

    // Back to the original chat: the staged question is still there for it.
    act(() => rerender(<Pane sessionId="chat-a" />))
    expect(card()).not.toBeNull()
    expect(screen.getByRole('textbox')).toHaveProperty('value', 'stale?')
  })

  it('dismisses from Ask without passing Escape to the running turn', () => {
    stageSideQuestion(STAGED)
    render(<Pane sessionId="chat-a" />)
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'why?' } })
    const cancel = vi.fn()
    window.addEventListener('keydown', cancel)
    try {
      const button = card()!.querySelector<HTMLButtonElement>('[data-slot="side-question-ask"]')!
      button.focus()
      fireEvent.keyDown(button, { key: 'Escape' })
      expect(cancel).not.toHaveBeenCalled()
      expect(card()).toBeNull()
    } finally {
      window.removeEventListener('keydown', cancel)
    }
  })

  it('starts a fresh question when another chat stages the same message id and excerpt', () => {
    stageSideQuestion(STAGED)
    const { rerender } = render(<Pane sessionId="chat-a" />)
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'typed in chat a' } })

    act(() => {
      stageSideQuestion({ ...STAGED, sessionId: 'chat-b' })
      rerender(<Pane sessionId="chat-b" />)
    })

    expect(screen.getByRole('textbox')).toHaveProperty('value', '')
  })

  it('refuses a submit whose staged entry was replaced after render', () => {
    stageSideQuestion(STAGED)
    render(<Pane sessionId="chat-a" />)
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'stale?' } })
    const form = card()!

    // The store moves on (same pane, other chat) before React re-renders this card: write the
    // atom's value without notifying, so the mounted card still holds its render-time props.
    ;($stagedSideQuestions as unknown as { value: object }).value = { 'pane-a': { ...STAGED, sessionId: 'chat-b' } }
    expect(card()).toBe(form)
    fireEvent.click(form.querySelector('[data-slot="side-question-ask"]')!)

    expect(submits).toHaveLength(0)
  })
})
