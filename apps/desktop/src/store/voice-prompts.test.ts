// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $clarifyRequests, $settledClarifyResults, setClarifyRequest } from './clarify'
import { $gateway } from './gateway'
import { clearAllPrompts, setApprovalRequest } from './prompts'
import { answerVoicePrompt, pendingVoicePrompt, spokenApproval, spokenChoice } from './voice-prompts'

const choices = ['Book the 7 pm table', 'Book the 8 pm table', 'Keep looking']

describe('voice answers to a card', () => {
  const request = vi.fn(async () => ({}))

  beforeEach(() => {
    request.mockClear()
    $gateway.set({ request } as unknown as ReturnType<typeof $gateway.get>)
  })

  afterEach(() => {
    $gateway.set(null)
    $clarifyRequests.set({})
    $settledClarifyResults.set({})
    clearAllPrompts()
  })

  function parkClarify(labels: null | string[]) {
    setClarifyRequest({
      questions: [{ choices: labels, multiSelect: false, qid: 'q0', question: 'What next?' }],
      requestId: 'voice-clarify',
      sessionId: 'voice-session'
    })

    return pendingVoicePrompt('voice-session')!
  }

  it('leaves a choice card pending for refusals, without sending inferred picks or free text', async () => {
    for (const said of [
      "don't send it",
      'no, not the second one',
      "no, don't",
      'No, option 2',
      'do not send',
      'I don’t want Send'
    ]) {
      const prompt = parkClarify(['Cancel', 'Send'])
      request.mockClear()

      await expect.soft(answerVoicePrompt(prompt, said), said).resolves.toBe(false)
      expect.soft(request, said).not.toHaveBeenCalled()
      expect.soft(pendingVoicePrompt(prompt.sessionId), said).toEqual(prompt)
    }
  })

  it('keeps exact labels, affirmative picks and free text, but never answers a settled card twice', async () => {
    const cases: Array<[null | string[], string, string]> = [
      [['Cancel', 'Send'], 'CANCEL!', 'Cancel'],
      [['Not now', 'Send'], 'Not now.', 'Not now'],
      [["Don't send", 'Send'], 'Don’t send.', "Don't send"],
      [['Cancel', 'Send'], 'Send', 'Send'],
      [['Cancel', 'Send'], 'please send it', 'Send'],
      [['Cancel', 'Send'], 'the second one', 'Send'],
      [['Cancel', 'Send'], 'option 2', 'Send'],
      [['Cancel', 'Send'], 'two', 'Send'],
      [['Paris', 'Paris, Texas'], 'the one in Paris Texas please', 'Paris, Texas'],
      [['Cancel', 'Send'], '  somewhere quieter  ', 'somewhere quieter'],
      [null, "  no, don't  ", "no, don't"]
    ]

    for (const [labels, said, answer] of cases) {
      const prompt = parkClarify(labels)
      request.mockClear()

      await expect(answerVoicePrompt(prompt, said), said).resolves.toBe(true)
      expect(request, said).toHaveBeenCalledExactlyOnceWith('clarify.lock', {
        answer,
        question_id: 'q0',
        request_id: 'voice-clarify'
      })
      expect(pendingVoicePrompt(prompt.sessionId), said).toBeNull()
      request.mockClear()
      await expect(answerVoicePrompt(prompt, said), said).resolves.toBe(false)
      expect(request, said).not.toHaveBeenCalled()
    }
  })

  it('names a clarify choice by ordinal, number or label', () => {
    expect(spokenChoice('The second one.', choices)).toBe('Book the 8 pm table')
    expect(spokenChoice('option 3', choices)).toBe('Keep looking')
    expect(spokenChoice('Number one please', choices)).toBe('Book the 7 pm table')
    expect(spokenChoice('the last', choices)).toBe('Keep looking')
    expect(spokenChoice('keep looking I guess', choices)).toBe('Keep looking')
    expect(spokenChoice('somewhere quieter', choices)).toBeNull()
  })

  it('hears yes and no for an approval, and nothing else', async () => {
    expect(spokenApproval('Yes, go ahead.')).toBe('once')
    expect(spokenApproval('go ahead')).toBe('once')
    expect(spokenApproval("No, don't do that.")).toBe('deny')
    expect(spokenApproval('what does it do?')).toBeNull()

    for (const [said, choice] of [
      ['Yes, go ahead.', 'once'],
      ["No, don't do that.", 'deny'],
      ['what does it do?', null]
    ] as const) {
      setApprovalRequest({
        command: 'example',
        description: 'Example',
        requestId: 'voice-approval',
        sessionId: 'voice-session'
      })
      const prompt = pendingVoicePrompt('voice-session')!
      request.mockClear()

      await expect(answerVoicePrompt(prompt, said), said).resolves.toBe(choice !== null)

      if (choice) {
        expect(request).toHaveBeenCalledWith(
          'approval.respond',
          {
            all: false,
            choice,
            request_id: 'voice-approval',
            session_id: 'voice-session'
          },
          expect.any(Number),
          undefined
        )
      } else {
        expect(request).not.toHaveBeenCalled()
        expect(pendingVoicePrompt('voice-session')).toEqual(prompt)
      }
    }
  })

  it.each([
    "Okay, don't run it.",
    'Sure... no, wait.',
    'Yeah no.',
    'Yes, actually no.',
    'Go ahead, never mind.',
    'Okay wait, cancel that.',
    'I don’t think so',
    'run it? no'
  ])('a refusal anywhere denies, even after a yes word: %j', said => {
    expect(spokenApproval(said)).toBe('deny')
  })

  it.each(['Okay, run it.', 'Yeah, go ahead and do it.', 'Sure, please.', 'Hermes, approve it.', 'Yes please'])(
    'a clearly affirmative answer approves: %j',
    said => {
      expect(spokenApproval(said)).toBe('once')
    }
  )

  it.each(['Yes, but delete the other folder first', 'okay so what does it touch', 'sure wait', 'maybe', 'Okay and', 'yes but', 'You sure?', 'Okay?', 'yes you can'])(
    'anything else stays pending: %j',
    said => {
      expect(spokenApproval(said)).toBeNull()
    }
  )

  it('a yes followed by any other word is never an approval', () => {
    const yeses = ['yes', 'okay', 'sure', 'go ahead', 'run it', 'yeah go ahead and do it']
    const extras = ['wait', 'and', 'then', 'you', 'can', 'first', 'what', 'maybe', 'later', 'but', 'it', 'that']

    for (const yes of yeses) {
      for (const extra of extras) {
        expect(spokenApproval(`${yes} ${extra}`)).not.toBe('once')
        expect(spokenApproval(`${extra} ${yes}`)).not.toBe('once')
      }
    }
  })

  it('prefers the whole label over a shorter one it contains', () => {
    const cities = ['Paris', 'Paris, Texas']

    expect(spokenChoice('Paris, Texas.', cities)).toBe('Paris, Texas')
    expect(spokenChoice('Paris', cities)).toBe('Paris')
    expect(spokenChoice('the one in Paris Texas please', cities)).toBe('Paris, Texas')
  })
})
