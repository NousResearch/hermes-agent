// @vitest-environment jsdom
import { afterEach, describe, expect, it } from 'vitest'

import {
  $stagedSideQuestions,
  captureSideQuestion,
  SIDE_QUESTION_EXCERPT_MAX,
  sideQuestionText,
  stagedSideQuestionFor,
  stageSideQuestion
} from './side-question-stage'

function transcript(surface: string, session: string, body: string) {
  const host = document.createElement('div')
  host.setAttribute('data-side-question-surface', surface)
  host.setAttribute('data-side-question-session', session)
  host.innerHTML = body
  document.body.append(host)

  return host
}

function select(from: Node, fromOffset: number, to: Node, toOffset: number) {
  const range = document.createRange()
  range.setStart(from, fromOffset)
  range.setEnd(to, toOffset)
  const selection = window.getSelection()!
  selection.removeAllRanges()
  selection.addRange(range)

  return selection
}

afterEach(() => {
  document.body.innerHTML = ''
  $stagedSideQuestions.set({})
})

describe('side question staging', () => {
  it('captures two sentences of one reply, attributed to the prompt that opened its turn', () => {
    const host = transcript(
      'pane-a',
      'session-1',
      `<div data-role="user" data-message-id="u1"><span data-slot="user-prompt-text">How do tides work?</span><time>4:54 AM</time></div>
       <div data-role="assistant" data-message-id="a1"><p id="p">The moon pulls the sea. The sun helps a little. Then more.</p></div>`
    )

    const text = host.querySelector('#p')!.firstChild!
    const capture = captureSideQuestion(select(text, 0, text, 47))

    expect(capture).toEqual({
      ok: true,
      staged: {
        excerpt: 'The moon pulls the sea. The sun helps a little.',
        messageId: 'a1',
        role: 'assistant',
        sessionId: 'session-1',
        surfaceId: 'pane-a',
        truncated: false,
        turnPrompt: 'How do tides work?'
      }
    })
  })

  it('refuses selections across messages or outside a transcript, and bounds long excerpts', () => {
    const host = transcript(
      'pane-a',
      'session-1',
      `<div data-role="assistant" data-message-id="a1"><p id="one">First reply.</p></div>
       <div data-role="assistant" data-message-id="a2"><p id="two">${'x'.repeat(SIDE_QUESTION_EXCERPT_MAX + 50)}</p></div>`
    )

    const outside = document.createElement('p')
    outside.textContent = 'sidebar text'
    document.body.append(outside)

    const one = host.querySelector('#one')!.firstChild!
    const two = host.querySelector('#two')!.firstChild!

    expect(captureSideQuestion(select(one, 0, two, 3))).toEqual({ ok: false, reason: 'spans-messages' })
    expect(captureSideQuestion(select(outside.firstChild!, 0, outside.firstChild!, 7))).toEqual({
      ok: false,
      reason: 'outside-transcript'
    })

    const long = captureSideQuestion(select(two, 0, two, SIDE_QUESTION_EXCERPT_MAX + 50))
    expect(long.ok && Array.from(long.staged.excerpt).length).toBe(SIDE_QUESTION_EXCERPT_MAX + 1)
    expect(long.ok && long.staged.truncated).toBe(true)
  })

  it('shows a staged question only in its own pane while that pane still shows its session', () => {
    const staged = {
      excerpt: 'Line one\nLine two',
      messageId: 'a1',
      role: 'assistant' as const,
      sessionId: 'session-1',
      surfaceId: 'pane-a',
      truncated: false,
      turnPrompt: 'How do tides work?'
    }

    stageSideQuestion(staged)
    const all = $stagedSideQuestions.get()

    expect(stagedSideQuestionFor(all, 'pane-a', 'session-1')).toEqual(staged)
    // The pane moved to another chat: the old selection must not follow it.
    expect(stagedSideQuestionFor(all, 'pane-a', 'session-2')).toBeNull()
    // Another tile showing the same chat did not make the selection.
    expect(stagedSideQuestionFor(all, 'pane-b', 'session-1')).toBeNull()

    expect(sideQuestionText(staged, '  why?  ', 'About this excerpt:')).toBe(
      '/btw why?\n\nAbout this excerpt:\n> Line one\n> Line two'
    )
  })
})
