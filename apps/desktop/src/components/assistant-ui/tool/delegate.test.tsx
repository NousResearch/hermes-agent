import { act, cleanup, render } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it } from 'vitest'

import { type SessionView, SessionViewProvider } from '@/app/chat/session-view'
import { I18nProvider } from '@/i18n/context'
import type { ChatMessage } from '@/lib/chat-messages'
import { $activeSessionId } from '@/store/session'
import {
  $subagentsBySession,
  clearSessionSubagents,
  reconcileSubagentSnapshot,
  upsertSubagent
} from '@/store/subagents'

import { DelegateTool } from './delegate'

const SESSION = 'sess-delegate-test'

function view(): SessionView {
  return {
    kind: 'primary',
    $runtimeId: atom<string | null>(SESSION),
    $storedId: atom<string | null>(null),
    $transcriptStoredId: atom<string | null>(null),
    $messages: atom<ChatMessage[]>([]),
    $busy: atom(false),
    $awaitingResponse: atom(false),
    $messagesEmpty: atom(true),
    $lastVisibleIsUser: atom(false),
    $turnStartedAt: atom<null | number>(null),
    $cwd: atom(''),
    $model: atom(''),
    $provider: atom(''),
    $fast: atom(false),
    $reasoningEffort: atom(''),
    $reasoningEffortPending: atom(false),
    $reasoningEffortWire: atom('')
  } satisfies SessionView
}

function renderCard(result?: unknown) {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <SessionViewProvider value={view()}>
        <DelegateTool args={{ tasks: [{ goal: 'Inspect the delegate card' }] }} result={result} toolCallId="call-1" />
      </SessionViewProvider>
    </I18nProvider>
  )
}

afterEach(() => {
  cleanup()
  clearSessionSubagents(SESSION)
  $subagentsBySession.set({})
  $activeSessionId.set(null)
})

describe('delegate execution location', () => {
  it('shows the reported host through sparse snapshots, live activity and completion, without guessing a default', () => {
    const child = { goal: 'Inspect the delegate card', subagent_id: 'worker' }
    const { container } = renderCard()
    expect(container.textContent).not.toMatch(/Local|Remote/)

    act(() => {
      upsertSubagent(
        SESSION,
        { ...child, machine: 'spark-0', remote: true, status: 'queued' },
        true,
        'subagent.spawn_requested'
      )
    })
    expect(container.textContent).toContain('Remote · spark-0')

    act(() => {
      upsertSubagent(SESSION, { ...child, status: 'running' }, true, 'subagent.start')
      reconcileSubagentSnapshot(SESSION, [child])
      upsertSubagent(SESSION, { ...child, text: 'Reviewing' }, false, 'subagent.progress')
    })
    expect(container.textContent).toContain('Remote · spark-0')

    act(() => upsertSubagent(SESSION, { ...child, status: 'completed' }, false, 'subagent.complete'))
    expect(container.textContent).toContain('Remote · spark-0')
  })

  it('does not infer locality from a machine name and accepts an explicit local completion', () => {
    const child = { goal: 'Inspect the delegate card', subagent_id: 'worker' }
    upsertSubagent(SESSION, { ...child, machine: 'desk', remote: 'false' }, true, 'subagent.start')
    const { container } = renderCard()
    expect(container.textContent).toContain('desk')
    expect(container.textContent).not.toMatch(/Local|Remote/)
    act(() => upsertSubagent(SESSION, { ...child, remote: false, status: 'completed' }, false, 'subagent.complete'))
    expect(container.textContent).toContain('Local · desk')
  })

  it('keeps the local host on a background card after the live roster is gone', () => {
    const result = { status: 'dispatched', placements: { '0': { machine: 'desk', remote: false } } }
    const { container } = renderCard(JSON.stringify(result))
    expect(container.textContent).toContain('Local · desk')
  })

  it.each([
    { results: [{ status: 'ok', route: { backend: 'cluster', machine: 'west' } }] },
    { status: 'dispatched', cluster_jobs: { '0': { machine: 'west', job_id: 'job-a' } } }
  ])('restores the machine from saved delegation result %#', result => {
    const { container } = renderCard(JSON.stringify(result))
    expect(container.textContent).toContain('Remote · west')
    expect(container.textContent).not.toContain('job-a')
  })
})

describe('delegate card fade', () => {
  // Scaffold opacity opens a stacking context. The activity ticker is a
  // transformed reel clipped to one line; when the mark sat on the wrapper
  // around both, the reel's clip degraded and every old activity line painted
  // through the current one (#105579). The mark belongs on the goal row; the
  // ticker stays outside it.
  it('does not put the activity ticker inside a scaffold fade', () => {
    $activeSessionId.set(SESSION)
    upsertSubagent(
      SESSION,
      {
        goal: 'Inspect the delegate card',
        status: 'running',
        subagent_id: 'delegate-tool:call-1:0',
        task_index: 0,
        text: 'Thinking about the card'
      },
      true,
      'subagent.thinking'
    )
    upsertSubagent(
      SESSION,
      {
        subagent_id: 'delegate-tool:call-1:0',
        task_index: 0,
        tool_name: 'terminal',
        tool_preview: 'git status'
      },
      false,
      'subagent.tool'
    )

    const { container } = renderCard()
    const ticker = container.querySelector('[data-tool-ticker]')
    const marked = container.querySelector('[data-conversation-scaffold]')

    expect(ticker).not.toBeNull()
    expect(marked).not.toBeNull()
    expect(ticker?.closest('[data-conversation-scaffold]')).toBeNull()
    // The card wrapper itself carries no mark — the fade is per surface, never
    // on a container (styles.css invariant).
    expect(container.querySelector('[data-delegate-card]')?.hasAttribute('data-conversation-scaffold')).toBe(false)
  })

  it('constrains the delegate card, row grid, and live ticker to a single column track', () => {
    $activeSessionId.set(SESSION)
    upsertSubagent(
      SESSION,
      {
        goal: 'Inspect the delegate card',
        status: 'running',
        subagent_id: 'delegate-tool:call-1:0',
        task_index: 0,
        text: 'Running checks'
      },
      true,
      'subagent.thinking'
    )

    const { container } = renderCard()
    const card = container.querySelector('[data-delegate-card]')
    const row = card?.firstElementChild
    const ticker = container.querySelector('[data-tool-ticker]')

    expect(card?.classList.contains('grid-cols-1')).toBe(true)
    expect(row?.classList.contains('grid-cols-1')).toBe(true)
    expect(ticker?.classList.contains('min-w-0')).toBe(true)
  })
})

// HADESK-597: the sweeping highlight on the activity line competed with the
// spinner beside the command that is actually running, and a second looping
// spinner on the card made several rows compete for the eye at once.
describe('delegate card animation budget', () => {
  it('keeps the live activity line steady and holds the status glyph still', () => {
    $activeSessionId.set(SESSION)
    upsertSubagent(
      SESSION,
      {
        goal: 'Inspect the delegate card',
        status: 'running',
        subagent_id: 'delegate-tool:call-1:0',
        task_index: 0,
        text: 'Running checks'
      },
      true,
      'subagent.thinking'
    )

    const { container } = renderCard()

    // The activity text reports progress by changing, not by sweeping.
    expect(container.querySelector('.shimmer')).toBeNull()
    expect(container.querySelector('[data-tool-ticker]')?.textContent).toBe('Running checks')
    // No looping glyph: the running command owns the only spinner on screen.
    expect(container.querySelector('.glyph-spinner')).toBeNull()
  })
})
