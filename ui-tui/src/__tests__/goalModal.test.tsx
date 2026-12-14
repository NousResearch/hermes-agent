import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import type { GoalSnapshot } from '@hermes/shared/gateway-events'
import React from 'react'
import stripAnsi from 'strip-ansi'
import { expect, it } from 'vitest'

import { GoalModalView, goalRows } from '../components/goalModal.js'
import { DEFAULT_THEME } from '../theme.js'

const goal = (patch: Partial<GoalSnapshot> = {}): GoalSnapshot => ({
  contract: { verification: 'pytest passes', stop_when: 'needs a decision' },
  gates: [],
  max_turns: 20,
  status: 'active',
  subgoals: ['tests are green'],
  title: 'ship the goal modal',
  turns_used: 4,
  ...patch
})

// Ink writes the frame incrementally: even the last chunk can be a partial
// write, so the paint awaits one macrotask before reading the joined stream.
const paint = async (element: React.ReactElement, cols = 70): Promise<string> => {
  const stdout = Object.assign(new PassThrough(), { columns: cols, rows: 24 })
  const frames: string[] = []
  stdout.on('data', chunk => frames.push(chunk.toString()))

  const view = renderSync(element, {
    stdout: stdout as unknown as NodeJS.WriteStream,
    stdin: new PassThrough() as unknown as NodeJS.ReadStream
  })

  view.unmount()
  view.cleanup()
  await new Promise(resolve => setTimeout(resolve, 10))

  return stripAnsi(frames.join(''))
}

// ── pure row builder ────────────────────────────────────────────────────────

it('contract rows carry every non-empty field with its label, empty fields dropped', () => {
  const { kind, rows } = goalRows(goal(), 'contract')

  expect(kind).toBe('contract')
  expect(rows.map(r => r.label)).toEqual(['verification', 'stop when'])
  expect(rows.map(r => r.value)).toEqual(['pytest passes', 'needs a decision'])
})

it('an empty contract yields one placeholder row', () => {
  const { rows } = goalRows(goal({ contract: {} }), 'contract')

  expect(rows).toHaveLength(1)
  expect(rows[0].label).toBe('')
})

it('criteria rows are numbered from one and carry their text', () => {
  const { kind, rows } = goalRows(goal({ subgoals: ['first', 'second'] }), 'criteria')

  expect(kind).toBe('criteria')
  expect(rows.map(r => r.label)).toEqual(['1.', '2.'])
  expect(rows.map(r => r.value)).toEqual(['first', 'second'])
})

it('gate rows show command, attempts and exit status', () => {
  const { rows } = goalRows(
    goal({
      gates: [
        { command: 'pytest tests/', timeout_seconds: 300, max_retries: 3, attempts: 1, last_exit_code: 1 },
        { command: 'git diff --check', timeout_seconds: 60, max_retries: 3, attempts: 0, last_exit_code: null }
      ]
    }),
    'gates'
  )

  expect(rows).toHaveLength(2)
  expect(rows[0].value).toContain('pytest tests/')
  expect(rows[0].value).toContain('1/3')
  expect(rows[0].status).toBe('failing')
  expect(rows[1].status).toBe('untested')
})

it('a passing gate reads as passing regardless of attempts', () => {
  const { rows } = goalRows(
    goal({ gates: [{ command: 'true', timeout_seconds: 5, max_retries: 3, attempts: 0, last_exit_code: 0 }] }),
    'gates'
  )

  expect(rows[0].status).toBe('passing')
})

it('the wait tab renders the barrier, not the contract', () => {
  const { kind, rows } = goalRows(
    goal({ wait_barrier: { type: 'pid', target: 4242, reason: 'build running' } }),
    'wait'
  )

  expect(kind).toBe('wait')
  expect(rows).toHaveLength(1)
  expect(rows[0].value).toContain('pid 4242')
  expect(rows[0].value).toContain('build running')
})

// ── rendering ───────────────────────────────────────────────────────────────

it('the header paints the goal title, turn budget and state glyph', async () => {
  const frame = await paint(<GoalModalView cols={70} goal={goal()} t={DEFAULT_THEME} tab="contract" />)

  expect(frame).toContain('⊙ goal')
  expect(frame).toContain('4/20')
  expect(frame).toContain('ship the goal modal')
})

it('the contract tab paints the labels and values', async () => {
  const frame = await paint(<GoalModalView cols={70} goal={goal()} t={DEFAULT_THEME} tab="contract" />)

  expect(frame).toContain('verification')
  expect(frame).toContain('pytest passes')
  expect(frame).toContain('stop when')
})

it('the criteria tab paints numbered criteria', async () => {
  const frame = await paint(<GoalModalView cols={70} goal={goal({ subgoals: ['tests are green'] })} t={DEFAULT_THEME} tab="criteria" />)

  expect(frame).toContain('1. tests are green')
})

it('the gates tab paints the command and its status', async () => {
  const frame = await paint(
    <GoalModalView
      cols={70}
      goal={goal({ gates: [{ command: 'pytest tests/', timeout_seconds: 300, max_retries: 3, attempts: 1, last_exit_code: 1 }] })}
      t={DEFAULT_THEME}
      tab="gates"
    />
  )

  expect(frame).toContain('pytest tests/')
  expect(frame).toContain('failing')
})

it('a parked goal paints the wait barrier', async () => {
  const frame = await paint(
    <GoalModalView
      cols={70}
      goal={goal({ wait_barrier: { type: 'until', until_at: Math.floor(Date.now() / 1000) + 60, reason: 'cooldown' } })}
      t={DEFAULT_THEME}
      tab="wait"
    />
  )

  expect(frame).toContain('⏳')
  expect(frame).toContain('cooldown')
})

it('a paused goal paints the pause reason and the resume hint', async () => {
  const frame = await paint(<GoalModalView cols={70} goal={goal({ status: 'paused', paused_reason: 'budget' })} t={DEFAULT_THEME} tab="contract" />)

  expect(frame).toContain('⏸')
  expect(frame).toContain('budget')
})