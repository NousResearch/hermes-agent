import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import type { GoalSnapshot } from '@hermes/shared/gateway-events'
import React from 'react'
import stripAnsi from 'strip-ansi'
import { expect, it } from 'vitest'

import { goalLine } from '../app/goalStatus.js'
import { GoalBarView } from '../components/goalBar.js'
import { DEFAULT_THEME } from '../theme.js'

const goal = (patch: Partial<GoalSnapshot> = {}): GoalSnapshot => ({
  contract: {},
  gates: [],
  max_turns: 20,
  status: 'active',
  subgoals: [],
  title: 'ship the goal bar',
  turns_used: 3,
  ...patch
})

const paint = (element: React.ReactElement): string => {
  const stdout = Object.assign(new PassThrough(), { columns: 60, rows: 10 })
  const frames: string[] = []
  stdout.on('data', chunk => frames.push(chunk.toString()))

  const view = renderSync(element, {
    stdout: stdout as unknown as NodeJS.WriteStream,
    stdin: new PassThrough() as unknown as NodeJS.ReadStream
  })

  view.unmount()
  view.cleanup()

  return stripAnsi(frames.join(''))
}

it('shows a standing goal (active, parked, paused) and hides it once done or cleared', () => {
  expect(goalLine(goal())).toMatchObject({ detail: '3/20 turns', glyph: '⊙', label: 'goal' })
  expect(
    goalLine(goal({ wait_barrier: { reason: 'build running', target: 'proc_1', type: 'session' } }))
  ).toMatchObject({ detail: 'on session proc_1 · build running · 3/20 turns', glyph: '⏳', label: 'goal parked' })
  // A paused goal holds until /goal resume (a user reply does not restart it): the bar says so
  // before the reason, which can be a long judge sentence the row truncates.
  expect(goalLine(goal({ paused_reason: 'budget', status: 'paused' }))).toMatchObject({
    detail: '/goal resume to continue · budget · 3/20 turns',
    label: 'goal paused'
  })
  // Paused waiting on the user: the next reply is checked against the blocker, so the bar says so.
  expect(goalLine(goal({ paused_reason: 'waiting on you: sign in over VNC', status: 'paused' }))).toMatchObject({
    detail: 'waiting on you — resumes when you reply that it is done, or /goal resume · sign in over VNC · 3/20 turns',
    label: 'goal waiting on you'
  })
  expect(
    goalLine(
      goal({
        gates: [{ attempts: 0, command: 'pytest', max_retries: 2, timeout_seconds: 60 }],
        subgoals: ['tests pass', 'docs updated']
      })
    )
  ).toMatchObject({ detail: '3/20 turns · 2 subgoals · 1 gate' })
  expect(goalLine(goal({ status: 'done' }))).toBeNull()
  expect(goalLine(null)).toBeNull()

  const painted = paint(<GoalBarView cols={58} line={goalLine(goal())} t={DEFAULT_THEME} />)
  expect(painted).toContain('⊙ goal · 3/20 turns · ship the goal bar')
  expect(paint(<GoalBarView cols={58} line={null} t={DEFAULT_THEME} />).trim()).toBe('')
})
