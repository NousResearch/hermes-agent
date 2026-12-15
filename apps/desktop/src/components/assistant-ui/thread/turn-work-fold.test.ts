import { describe, expect, it } from 'vitest'

import { ALL_PARTS, turnWorkFold, turnWorkRow, workFolded } from './turn-work-fold'

const thought = { type: 'reasoning' }
const said = { type: 'text' }
const ran = (completedAt: number) => ({ args: { command: 'ls' }, completedAt, toolName: 'terminal', type: 'tool-call' })

describe('turnWorkFold', () => {
  it('keeps the answer and elapsed time when an older sealed interim trails the reply', () => {
    const reply = turnWorkRow('reply', [ran(3439), { type: 'text', text: 'done' }])
    const old = turnWorkRow('old', [ran(101), { type: 'text', text: 'checking' }], {
      interim: true,
      timelineTimestamp: 99,
      timelineCompletedAt: 102
    })
    const fold = turnWorkFold([reply, old], 3430)
    expect(fold?.cutoffs).toEqual({ reply: 0, old: ALL_PARTS })
    expect(fold?.durationS).toBe(9)
    // With no prompt clock or no other text, don't lose the only candidate answer.
    expect(turnWorkFold([reply, old])?.cutoffs.old).toBe(0)
    expect(turnWorkFold([old], 3430)?.cutoffs.old).toBe(0)
  })

  it('folds every bubble up to the last thought or call, leaving the answer after it', () => {
    // The live view spreads one turn over bubbles: narration + call, then more work, then the answer.
    const fold = turnWorkFold(
      [
        turnWorkRow('a', [thought, said, ran(110)]),
        turnWorkRow('b', [said, ran(130), thought, said, said]),
        turnWorkRow('c', [said])
      ],
      100
    )

    expect(fold?.cutoffs).toEqual({ a: ALL_PARTS, b: 2, c: -1 })
    // Not timed live (a reloaded chat): prompt to the last thing the turn did.
    expect(fold?.durationS).toBe(30)
  })

  it('leaves a turn that only thought unfolded, its thinking already one line', () => {
    expect(turnWorkFold([turnWorkRow('a', [thought, said])], 100)).toBeNull()
    // A silent tool draws no row, so it is no work to fold either.
    expect(turnWorkFold([turnWorkRow('a', [{ toolName: 'todo', type: 'tool-call' }, said])])).toBeNull()
  })

  it('keeps an answer written beside a closing todo update out of the fold', () => {
    // Narration + a real call, then the answer in the same step as a silent todo_list call.
    const fold = turnWorkFold([
      turnWorkRow('a', [said, ran(110)]),
      turnWorkRow('b', [said, { toolName: 'todo_list', type: 'tool-call' }]),
      turnWorkRow('c', [])
    ])

    expect(fold?.cutoffs).toEqual({ a: 1, b: -1, c: -1 })
  })

  it('ends the work at the last thought or call before the answer, so late work never folds it', () => {
    const answer = { text: 'FINAL', type: 'text' }

    // A thought arriving after the answer, in a bubble of its own: it folds, the answer stays.
    expect(turnWorkFold([turnWorkRow('a', [thought, ran(110), answer]), turnWorkRow('b', [thought])])?.cutoffs).toEqual(
      { a: 1, b: ALL_PARTS }
    )
    // The same thought landing in the answer's own bubble.
    expect(turnWorkFold([turnWorkRow('a', [ran(110), answer, thought])])?.cutoffs).toEqual({ a: 0 })
  })

  it("folds a late call after a text-only answer, even when it is the turn's first work", () => {
    const answer = { text: 'All set.', type: 'text' }
    const fold = turnWorkFold([turnWorkRow('answer', [answer]), turnWorkRow('late', [ran(120)])], 100)

    expect(fold?.cutoffs).toEqual({ answer: -1, late: ALL_PARTS })
    expect(fold?.durationS).toBe(20)
    // A late thought alone is still no tool work, so nothing folds.
    expect(turnWorkFold([turnWorkRow('answer', [answer]), turnWorkRow('late', [thought])], 100)).toBeNull()
  })

  it("folds a late call that shares the answer's bubble, the answer text still showing", () => {
    const answer = { text: 'All set.', type: 'text' }
    const foldedParts = (fold: ReturnType<typeof turnWorkFold>, count: number) =>
      fold && Array.from({ length: count }, (_, index) => workFolded(fold, 'a', index))

    // History appends a settled late call to the answer's bubble: [answer, call].
    const alone = turnWorkFold([turnWorkRow('a', [answer, ran(120)])], 100)

    expect(foldedParts(alone, 2)).toEqual([false, true])
    expect(alone?.durationS).toBe(20)
    // With work before the answer too: [call, answer, call, thought].
    expect(foldedParts(turnWorkFold([turnWorkRow('a', [ran(110), answer, ran(130), thought])], 100), 4)).toEqual([
      true,
      false,
      true,
      true
    ])
    // A late thought alone is still no tool work, so nothing folds.
    expect(turnWorkFold([turnWorkRow('a', [answer, thought])], 100)).toBeNull()
  })

  it('leaves a turn whose only calls stay outside the fold unfolded, so no empty "Worked for" line', () => {
    // Generated images stay in the chat when the work folds; a fold over them alone would open onto nothing.
    const image = { args: { prompt: 'orb' }, completedAt: 120, toolName: 'image_generate', type: 'tool-call' }

    expect(turnWorkFold([turnWorkRow('a', [image, image]), turnWorkRow('b', [said])], 100)).toBeNull()
    // One hidden call alongside them is work again, and the fold keeps the images out of it.
    expect(turnWorkFold([turnWorkRow('a', [image, ran(130)]), turnWorkRow('b', [said])], 100)?.cutoffs).toEqual({
      a: 1,
      b: -1
    })
  })
})
