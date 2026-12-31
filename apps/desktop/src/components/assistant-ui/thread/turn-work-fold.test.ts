import { describe, expect, it } from 'vitest'

import { ALL_PARTS, turnWorkFold, turnWorkRow, workFolded } from './turn-work-fold'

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

  it('a line of several names no length longer than the measured turn (a gateway whose clock differs)', () => {
    const lines = (skew: number) => {
      const call = (at: number) => ({ ...ran(at + skew), timestamp: at })
      const parts = [call(104), { text: 'x '.repeat(700), type: 'text' }, call(108), { text: 'Done.', type: 'text' }]

      return turnWorkFold([turnWorkRow('a', parts, { durationS: 10 })], 100)?.runs.map(run => run.durationS)
    }

    expect(lines(2)).toEqual([2, 2])
    expect(lines(300)).toEqual([undefined, undefined])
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

const connection = (result?: unknown) => ({
  args: { action: 'status' },
  completedAt: 156,
  result,
  timestamp: 100,
  toolName: 'manage_connections',
  toolResultMetadata: result === undefined ? undefined : { duration_s: 4 },
  type: 'tool-call'
})

describe('work summary actions', () => {
  it('folds a settled connection into its own action with its own duration', () => {
    const fold = turnWorkFold([turnWorkRow('a', [connection({ targets: [] }), { text: 'Done', type: 'text' }])], 100)

    expect(fold?.actions).toHaveLength(1)
    expect(fold?.actions[0]).toMatchObject({
      connection: { action: 'status', failed: false, names: [] },
      durationS: 4
    })
    // The call's reported length wins over the turn's own span (100 -> 156).
    expect(fold?.actions[0]?.durationS).toBe(4)
  })

  it('keeps a live connection offer out of the fold, and settled work still folds', () => {
    const fold = turnWorkFold(
      [turnWorkRow('a', [connection(undefined), ran(130)]), turnWorkRow('b', [{ text: 'Answer', type: 'text' }])],
      100
    )

    expect(fold?.actions.map(action => action.toolName)).toEqual(['terminal'])
    // Only the live card stays out; the terminal call still folds.
    expect(fold?.cutoffs).toEqual({ a: 1, b: -1 })
  })

  it('carries delegated children as named tasks, with each child’s own length', () => {
    const delegate = {
      args: { tasks: [{ goal: "Tomorrow's events" }, { goal: 'Inbox reminders' }] },
      completedAt: 160,
      result: {
        results: [
          { duration_seconds: 56, status: 'ok', summary: 'Checked calendar connection' },
          { duration_seconds: 4, status: 'ok', summary: 'Checked inbox connection' }
        ]
      },
      timestamp: 100,
      toolCallId: 'delegate-1',
      toolName: 'delegate_task',
      type: 'tool-call'
    }
    const fold = turnWorkFold([turnWorkRow('a', [delegate, { text: 'Done', type: 'text' }])], 100)
    const tasks = fold?.actions[0]?.tasks

    expect(tasks?.map(task => [task.goal, task.status, task.durationSeconds])).toEqual([
      ["Tomorrow's events", 'complete', 56],
      ['Inbox reminders', 'complete', 4]
    ])
    // The fold's own duration is the turn's, never passed off as one child's.
    expect(fold?.actions[0]?.durationS).toBe(60)
  })

  it('reports only targets that actually connected on partial multi-app settlement', () => {
    const partial = {
      args: { action: 'connect', targets: ['gmail', 'googlecalendar'] },
      completedAt: 112,
      result: {
        targets: [
          { name: 'gmail', state: 'connected' },
          { name: 'googlecalendar', state: 'not_connected' }
        ]
      },
      timestamp: 100,
      toolName: 'manage_connections',
      type: 'tool-call'
    }
    const fold = turnWorkFold([turnWorkRow('a', [partial, { text: 'Done', type: 'text' }])], 100)

    expect(fold?.actions[0]?.connection).toEqual({
      action: 'connect',
      failed: false,
      names: ['gmail']
    })
  })

  it('keeps sub-second child durations unrounded and does not own failed/sealed/dispatched delegations', () => {
    const fast = {
      args: { tasks: [{ goal: 'Quick lookup' }] },
      completedAt: 101,
      result: { results: [{ duration_seconds: 0.4, status: 'ok', summary: 'Checked cache' }] },
      timestamp: 100,
      toolCallId: 'delegate-fast',
      toolName: 'delegate_task',
      type: 'tool-call'
    }
    const failed = {
      args: { tasks: [{ goal: 'Broken task' }] },
      completedAt: 102,
      isError: true,
      result: { error: 'batch rejected' },
      timestamp: 100,
      toolCallId: 'delegate-err',
      toolName: 'delegate_task',
      type: 'tool-call'
    }
    const dispatched = {
      args: { tasks: [{ goal: 'Background crawl' }] },
      completedAt: 102,
      result: { status: 'dispatched' },
      timestamp: 100,
      toolCallId: 'delegate-bg',
      toolName: 'delegate_task',
      type: 'tool-call'
    }

    expect(
      turnWorkFold([turnWorkRow('a', [fast, { text: 'Done', type: 'text' }])], 100)?.actions[0]?.tasks?.[0]
        ?.durationSeconds
    ).toBe(0.4)
    expect(
      turnWorkFold([turnWorkRow('a', [failed, { text: 'Done', type: 'text' }])], 100)?.actions[0]?.tasks
    ).toBeUndefined()
    expect(
      turnWorkFold([turnWorkRow('a', [dispatched, { text: 'Done', type: 'text' }])], 100)?.actions[0]?.tasks
    ).toBeUndefined()
  })

  it('marks an all-skipped connection offer as skipped rather than failed', () => {
    const skipped = {
      args: { action: 'connect', targets: ['gmail'] },
      completedAt: 105,
      result: { targets: [{ name: 'gmail', state: 'skipped' }] },
      timestamp: 100,
      toolName: 'manage_connections',
      type: 'tool-call'
    }
    const fold = turnWorkFold([turnWorkRow('a', [skipped, { text: 'Okay', type: 'text' }])], 100)

    expect(fold?.actions[0]?.connection).toEqual({
      action: 'connect',
      failed: false,
      names: ['gmail'],
      skipped: true
    })
  })
})
