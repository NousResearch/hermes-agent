import { act, cleanup, render, screen } from '@testing-library/react'
import type { WritableAtom } from 'nanostores'
import { StrictMode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { MachineUpdateRun } from '@/lib/machine-update-rules'
import { $machineUpdateMessages, $machineUpdateRuns } from '@/store/machine-update-progress'

import { machineUpdateCopy, type MachineUpdateFacts, machineUpdateView } from './machine-update-copy'
import { MachineUpdateAnnouncer, MachineUpdateLine } from './machine-update-line'

// The store hands out a read-only view; these tests put a run in it directly.
const runs = $machineUpdateRuns as WritableAtom<Record<string, MachineUpdateRun>>
const messages = $machineUpdateMessages as WritableAtom<Record<string, string>>
const NOW = Date.parse('2026-12-27T10:00:00Z')

const run = (over: Partial<MachineUpdateRun> = {}): MachineUpdateRun => ({
  accepted: true,
  actionId: 'a1',
  borrowedReceipt: null,
  connectionId: 'homelab',
  observedMs: 0,
  orphanMs: 0,
  owed: false,
  phase: 'updating',
  reason: null,
  runId: 'r1',
  silentMs: 0,
  startedAt: NOW - 184_000,
  step: null,
  targetHash: 't',
  waitingCount: 0,
  ...over
})

beforeEach(() => void vi.useFakeTimers({ now: NOW }))

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.useRealTimers()
})

const STATES: [string, Partial<MachineUpdateRun>, MachineUpdateFacts, string][] = [
  ['just started', { phase: 'starting' }, {}, 'Getting ready… step 1 of 5·3:04'],
  ['on a step', { step: 4 }, {}, 'Building… step 4 of 5·3:04'],
  ['no steps reported', {}, {}, 'Updating…·3:04'],
  ['waiting for one task', { phase: 'waiting', waitingCount: 1 }, {}, 'Waiting for 1 running task·3:04'],
  ['waiting for several', { phase: 'waiting', waitingCount: 3 }, {}, 'Waiting for 3 running tasks·3:04'],
  ['waiting, count unknown', { phase: 'waiting' }, {}, 'Waiting for running work·3:04'],
  ['quiet for a while', { silentMs: 59_000, step: 5 }, {}, 'Restarting… step 5 of 5·3:04'],
  ['quiet for a minute', { silentMs: 60_000, step: 5 }, {}, 'Trying to reach it again…·3:04'],
  ['done', { phase: 'done' }, { version: '1.1.1' }, 'Updated to v1.1.1'],
  ['done, version unknown', { phase: 'done' }, {}, 'Updated'],
  [
    'done, a step left',
    { owed: true, phase: 'done' },
    { message: 'restart the gateway' },
    'Updated, but one step is left: restart the gateway'
  ],
  ['done, an unnamed step left', { owed: true, phase: 'done' }, {}, 'Updated, but one step is left'],
  ['failed', { phase: 'failed' }, { message: 'not enough disk space' }, 'Update failed: not enough disk space'],
  ['failed, no reason given', { phase: 'failed' }, {}, 'Update failed'],
  ['cancelled', { phase: 'cancelled' }, {}, 'Update cancelled'],
  ['not confirmed', { phase: 'unknown' }, {}, 'Couldn’t confirm this update'],
  ['signed out', { phase: 'sign-in' }, {}, 'Sign in to see this update']
]

it.each(STATES)('%s', (_name, over, facts, text) => {
  const { container } = render(<MachineUpdateLine facts={facts} run={run(over)} />)

  expect(container.textContent).toBe(text)
})

it('shows one spinner while it runs and none after', () => {
  const spinners = (container: HTMLElement) => container.querySelectorAll('[data-glyph="spinner"]').length
  const { container, rerender } = render(<MachineUpdateLine facts={{}} run={run()} />)
  expect(spinners(container)).toBe(1)

  rerender(<MachineUpdateLine facts={{}} run={run({ phase: 'done' })} />)
  expect(spinners(container)).toBe(0)
})

it('keeps counting from the start of the update', () => {
  // eslint-disable-next-line no-restricted-globals -- the clock runs only while the live document has focus
  vi.spyOn(document, 'hasFocus').mockReturnValue(true)
  render(<MachineUpdateLine facts={{}} run={run()} />)
  act(() => void vi.advanceTimersByTime(2_000))

  expect(screen.getByText('3:06')).toBeTruthy()
})

describe('a finished update', () => {
  const page = (name: string) => (
    <StrictMode>
      <MachineUpdateAnnouncer connections={[]} key={name} />
    </StrictMode>
  )

  afterEach(() => runs.set({}))

  it('stays while its page is open', async () => {
    runs.set({ homelab: run({ phase: 'done' }) })
    render(page('machines'))
    await act(async () => undefined)

    expect(runs.get().homelab?.phase).toBe('done')
  })

  it('goes when the user moves to another page that lists the machines', async () => {
    runs.set({ homelab: run({ phase: 'done' }), studio: run({ connectionId: 'studio' }) })
    const { rerender } = render(page('machines'))
    rerender(page('about'))
    await act(async () => undefined)

    expect(Object.keys(runs.get())).toEqual(['studio'])
  })
})

it('says a failure once, not again with another machine’s next step', () => {
  const machine = (id: string, label: string) => ({ id, kind: 'remote', label }) as never
  const studio = run({ connectionId: 'studio', runId: 'r2', step: 2 })
  render(<MachineUpdateAnnouncer connections={[machine('homelab', 'Homelab'), machine('studio', 'Studio')]} />)
  act(() => {
    messages.set({ r1: 'busy' })
    runs.set({ homelab: run({ phase: 'failed' }), studio })
  })
  expect(screen.getByRole('status').textContent).toContain('Homelab: Update failed: busy')

  act(() => runs.set({ ...runs.get(), studio: { ...studio, step: 3 } }))
  expect(screen.getByRole('status').textContent).toBe('Studio: Installing…')
  act(() => {
    messages.set({})
    runs.set({})
  })
})

it('speaks every language it is offered in', () => {
  const english = machineUpdateCopy('en')

  for (const locale of ['de', 'es', 'fr', 'ja', 'zh', 'zh-hant', 'ru', 'ar'] as const) {
    const copy = machineUpdateCopy(locale)

    for (const [name, over, facts] of STATES) {
      const translated = machineUpdateView(run(over), copy, facts).text
      expect(translated, `${locale}: ${name}`).not.toBe(machineUpdateView(run(over), english, facts).text)
      expect(translated).not.toContain('undefined')
    }
  }
})
