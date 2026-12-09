import { describe, expect, it } from 'vitest'

import { ALL_PARTS, turnWorkFold, turnWorkRow } from './turn-work-fold'

const thought = { type: 'reasoning' }
const said = { type: 'text' }
const ran = (completedAt: number) => ({ args: { command: 'ls' }, completedAt, toolName: 'terminal', type: 'tool-call' })

describe('turnWorkFold', () => {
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

  it('keeps the answer visible when work trails it (a verify-on-stop pass)', () => {
    // The reply seals as its own bubble, THEN a verification call runs. Folding
    // everything before the last call erased the streamed reply from the
    // transcript while the store kept it — the reply must stay painted.
    const prose = (text: string) => ({ type: 'text', text } as const)

    expect(turnWorkFold([turnWorkRow('a-reply', [prose('the answer')]), turnWorkRow('a-verify', [ran(110)])], 100)?.cutoffs).toEqual({
      'a-reply': -1,
      'a-verify': 0
    })
  })

  it('keeps only the last prose row out of the fold; earlier narration still folds', () => {
    const prose = (text: string) => ({ type: 'text', text } as const)

    // Narration, a call, the answer, then a trailing call: the answer survives,
    // the narration and both calls fold.
    expect(
      turnWorkFold(
        [turnWorkRow('a', [prose('narration')]), turnWorkRow('b', [ran(110)]), turnWorkRow('c', [prose('the answer')]), turnWorkRow('d', [ran(130)])],
        100
      )?.cutoffs
    ).toEqual({ a: ALL_PARTS, b: ALL_PARTS, c: -1, d: 0 })
  })

  it('still folds prose that precedes its own bubble\'s last work (narration, not the answer)', () => {
    const prose = (text: string) => ({ type: 'text', text } as const)

    // The protection covers post-work prose: text the bubble said BEFORE its
    // own last call stays narration and folds with the work, as before.
    expect(turnWorkFold([turnWorkRow('a', [{ type: 'reasoning' }, prose('narration'), ran(110)])], 100)?.cutoffs).toEqual({
      a: 2
    })
  })
})
