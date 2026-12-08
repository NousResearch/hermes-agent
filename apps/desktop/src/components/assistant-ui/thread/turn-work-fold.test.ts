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
})
