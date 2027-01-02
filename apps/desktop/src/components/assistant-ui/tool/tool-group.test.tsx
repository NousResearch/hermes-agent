import { type ThreadMessage } from '@assistant-ui/react'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, assert, beforeEach, describe, expect, it, vi } from 'vitest'

import { $displayTimestamps } from '@/store/display-timestamps'
import { clearAllPrompts, setApprovalRequest } from '@/store/prompts'
import { $activeSessionId } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import { clearDismissedToolRows } from '@/store/tool-dismiss'
import { $toolDisclosureStates } from '@/store/tool-view'

import { stubThreadEnvironment, stubThreadViewportSize, ThreadRuntime } from '../test-utils'
import { Thread } from '../thread'
import { formatTimelineRange } from '../thread/timestamp'

import { ToolRecordViewContext } from './fallback'

// Timeline timestamps render only when `display.timestamps` is enabled.
$displayTimestamps.set(true)

// Tool runs retain their own disclosure behavior. Approvals belong to a
// persistent transcript host outside those runs, so collapsing or mounting a
// tool row cannot hide or relocate the decision.

const createdAt = new Date('2026-06-03T00:00:00.000Z')

const resizeObservers = new Set<TestResizeObserver>()

// This suite drives resizes by hand, so it needs observers it can reach.
class TestResizeObserver {
  private target: Element | null = null

  constructor(private readonly callback: ResizeObserverCallback) {
    resizeObservers.add(this)
  }

  observe(target: Element) {
    this.target = target
  }

  unobserve() {}

  disconnect() {
    resizeObservers.delete(this)
  }
}

stubThreadEnvironment()
stubThreadViewportSize()
vi.stubGlobal('ResizeObserver', TestResizeObserver)

// A running assistant message with two tools: a completed read_file plus a
// pending terminal (no result), rendered as a flat two-row list.
function groupedPendingMessage(): ThreadMessage {
  return {
    id: 'assistant-group-1',
    role: 'assistant',
    content: [
      {
        type: 'tool-call',
        toolCallId: 'read-1',
        toolName: 'read_file',
        args: { path: '/etc/hosts' },
        argsText: JSON.stringify({ path: '/etc/hosts' }),
        result: { content: '127.0.0.1 localhost' }
      },
      {
        type: 'tool-call',
        toolCallId: 'term-1',
        toolName: 'terminal',
        args: { command: 'rm -rf /tmp/x' },
        argsText: JSON.stringify({ command: 'rm -rf /tmp/x' })
      }
    ],
    status: { type: 'running' },
    createdAt,
    metadata: {
      unstable_state: null,
      unstable_annotations: [],
      unstable_data: [],
      steps: [],
      custom: {}
    }
  } as unknown as ThreadMessage
}

function pendingOnlyMessage(): ThreadMessage {
  return {
    id: 'assistant-pending-only',
    role: 'assistant',
    content: [
      {
        type: 'tool-call',
        toolCallId: 'term-only',
        toolName: 'terminal',
        args: { command: 'sleep 10' },
        argsText: JSON.stringify({ command: 'sleep 10' })
      }
    ],
    status: { type: 'running' },
    createdAt,
    metadata: {
      unstable_state: null,
      unstable_annotations: [],
      unstable_data: [],
      steps: [],
      custom: {}
    }
  } as unknown as ThreadMessage
}

function completedOnlyMessage(): ThreadMessage {
  return {
    id: 'assistant-completed-only',
    role: 'assistant',
    content: [
      {
        type: 'tool-call',
        toolCallId: 'read-only',
        toolName: 'read_file',
        args: { path: '/etc/hosts' },
        argsText: JSON.stringify({ path: '/etc/hosts' }),
        timestamp: createdAt.getTime() / 1000 + 10.125,
        completedAt: createdAt.getTime() / 1000 + 12.875,
        result: { content: '127.0.0.1 localhost' }
      }
    ],
    status: { type: 'complete', reason: 'stop' },
    createdAt,
    metadata: {
      unstable_state: null,
      unstable_annotations: [],
      unstable_data: [],
      steps: [],
      custom: {}
    }
  } as unknown as ThreadMessage
}

// Two settled activity calls in a row, so the run earns a summary line and
// collapses behind it.
function settledRunMessage(): ThreadMessage {
  return {
    id: 'assistant-settled-run',
    role: 'assistant',
    content: [
      {
        type: 'tool-call',
        toolCallId: 'read-2',
        toolName: 'read_file',
        args: { path: '/repo/src/wiring.tsx' },
        argsText: JSON.stringify({ path: '/repo/src/wiring.tsx' }),
        timestamp: createdAt.getTime() / 1000 + 20,
        completedAt: createdAt.getTime() / 1000 + 21,
        result: { content: 'export const Wiring = () => null' }
      },
      {
        type: 'tool-call',
        toolCallId: 'term-3',
        toolName: 'terminal',
        args: { command: 'ls -la' },
        argsText: JSON.stringify({ command: 'ls -la' }),
        timestamp: createdAt.getTime() / 1000 + 22,
        completedAt: createdAt.getTime() / 1000 + 23.5,
        result: { exit_code: 0, stdout: 'wiring.tsx' }
      }
    ],
    status: { type: 'complete', reason: 'stop' },
    createdAt,
    metadata: {
      unstable_state: null,
      unstable_annotations: [],
      unstable_data: [],
      steps: [],
      custom: {}
    }
  } as unknown as ThreadMessage
}

// Activity, an edit, then more activity — all adjacent, so assistant-ui hands
// the whole stretch over as one group. The edit is the deliverable and has to
// survive that as its own card.
function editBetweenRunsMessage(): ThreadMessage {
  return {
    id: 'assistant-edit-between-runs',
    role: 'assistant',
    content: [
      {
        type: 'tool-call',
        toolCallId: 'read-5',
        toolName: 'read_file',
        args: { path: '/repo/src/a.ts' },
        argsText: JSON.stringify({ path: '/repo/src/a.ts' }),
        result: { content: 'a' }
      },
      {
        type: 'tool-call',
        toolCallId: 'search-3',
        toolName: 'search_files',
        args: { query: 'toolRuns' },
        argsText: JSON.stringify({ query: 'toolRuns' }),
        result: { hits: [] }
      },
      {
        type: 'tool-call',
        toolCallId: 'patch-2',
        toolName: 'patch',
        args: { path: '/repo/src/wiring.tsx' },
        argsText: JSON.stringify({ path: '/repo/src/wiring.tsx' }),
        result: { path: '/repo/src/wiring.tsx', inline_diff: '--- a\n+++ b\n+added line\n-removed line' }
      },
      {
        type: 'tool-call',
        toolCallId: 'read-6',
        toolName: 'read_file',
        args: { path: '/repo/src/b.ts' },
        argsText: JSON.stringify({ path: '/repo/src/b.ts' }),
        result: { content: 'b' }
      },
      {
        type: 'tool-call',
        toolCallId: 'term-4',
        toolName: 'terminal',
        args: { command: 'ls' },
        argsText: JSON.stringify({ command: 'ls' }),
        result: { exit_code: 0 }
      }
    ],
    status: { type: 'complete', reason: 'stop' },
    createdAt,
    metadata: {
      unstable_state: null,
      unstable_annotations: [],
      unstable_data: [],
      steps: [],
      custom: {}
    }
  } as unknown as ThreadMessage
}

// A finished turn that left a call without a result — interrupted, or the
// result landed elsewhere. The run is history and has to behave like it.
function abandonedRunMessage(): ThreadMessage {
  return {
    id: 'assistant-abandoned-run',
    role: 'assistant',
    content: [
      {
        type: 'tool-call',
        toolCallId: 'read-3',
        toolName: 'read_file',
        args: { path: '/repo/src/status.tsx' },
        argsText: JSON.stringify({ path: '/repo/src/status.tsx' }),
        result: { content: 'export const Status = () => null' }
      },
      {
        type: 'tool-call',
        toolCallId: 'search-1',
        toolName: 'search_files',
        args: { query: 'toolRuns' },
        argsText: JSON.stringify({ query: 'toolRuns' })
      }
    ],
    status: { type: 'complete', reason: 'stop' },
    createdAt,
    metadata: {
      unstable_state: null,
      unstable_annotations: [],
      unstable_data: [],
      steps: [],
      custom: {}
    }
  } as unknown as ThreadMessage
}

// The gap between one sequential call finishing and the next arriving: the
// turn is still running, the run is still the tail, but for this instant every
// call has a result.
function betweenSequentialCallsMessage(): ThreadMessage {
  return {
    id: 'assistant-between-calls',
    role: 'assistant',
    content: [
      {
        type: 'tool-call',
        toolCallId: 'term-a',
        toolName: 'terminal',
        args: { command: 'sleep 2; echo alpha' },
        argsText: JSON.stringify({ command: 'sleep 2; echo alpha' }),
        result: { exit_code: 0, stdout: 'alpha' }
      },
      {
        type: 'tool-call',
        toolCallId: 'term-b',
        toolName: 'terminal',
        args: { command: 'sleep 2; echo bravo' },
        argsText: JSON.stringify({ command: 'sleep 2; echo bravo' }),
        result: { exit_code: 0, stdout: 'bravo' }
      }
    ],
    status: { type: 'running' },
    createdAt,
    metadata: {
      unstable_state: null,
      unstable_annotations: [],
      unstable_data: [],
      steps: [],
      custom: {}
    }
  } as unknown as ThreadMessage
}

// Still streaming, but the agent has moved past its first run and left both of
// its calls unresolved. Only the run at the tail is still live.
function movedOnMessage(): ThreadMessage {
  return {
    id: 'assistant-moved-on',
    role: 'assistant',
    content: [
      {
        type: 'tool-call',
        toolCallId: 'read-4',
        toolName: 'read_file',
        args: { path: '/repo/src/status.tsx' },
        argsText: JSON.stringify({ path: '/repo/src/status.tsx' })
      },
      {
        type: 'tool-call',
        toolCallId: 'search-2',
        toolName: 'search_files',
        args: { query: 'toolRuns' },
        argsText: JSON.stringify({ query: 'toolRuns' })
      },
      { type: 'text', text: 'Let me read the rest of the file.' },
      {
        type: 'tool-call',
        toolCallId: 'term-2',
        toolName: 'terminal',
        args: { command: 'ls' },
        argsText: JSON.stringify({ command: 'ls' })
      }
    ],
    status: { type: 'running' },
    createdAt,
    metadata: {
      unstable_state: null,
      unstable_annotations: [],
      unstable_data: [],
      steps: [],
      custom: {}
    }
  } as unknown as ThreadMessage
}

const GroupHarness = ({ message }: { message: ThreadMessage }) => (
  <ThreadRuntime messages={[message]}>
    <Thread />
  </ThreadRuntime>
)

// A finished record shown outside a chat (a group chat's tool record) is the
// one place a run of calls still sums into a single line; a chat lists every
// call and folds the finished turn as a whole (thread/turn-work-fold.tsx).
const RecordHarness = ({ message }: { message: ThreadMessage }) => (
  <ToolRecordViewContext.Provider value>
    <GroupHarness message={message} />
  </ToolRecordViewContext.Provider>
)

beforeEach(() => {
  clearAllPrompts()
  $activeSessionId.set('sess-1')
  $toolDisclosureStates.set({})
  clearDismissedToolRows()
})

afterEach(() => {
  cleanup()
  clearAllPrompts()
  $activeSessionId.set(null)
  clearDismissedToolRows()
})

describe('settled tool run in a record', () => {
  it('collapses to a summary line naming the work', async () => {
    const { container } = render(<RecordHarness message={settledRunMessage()} />)

    expect(await screen.findByText('Explored wiring.tsx, ran 1 command')).toBeTruthy()
    expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(0)
  })

  it('expands to the underlying rows when the summary is clicked', async () => {
    const { container } = render(<RecordHarness message={settledRunMessage()} />)

    fireEvent.click(await screen.findByText('Explored wiring.tsx, ran 1 command'))

    await waitFor(() => {
      expect(container.querySelectorAll('[data-tool-row]').length).toBeGreaterThan(0)
    })
  })

  it('leaves a lone tool call as its own row, with no summary above it', async () => {
    const { container } = render(<GroupHarness message={completedOnlyMessage()} />)

    await waitFor(() => {
      expect(container.querySelectorAll('[data-tool-row]').length).toBe(1)
    })
    expect(container.querySelector('[data-tool-summary]')).toBeNull()
  })
})

// A chat's work log is one row per call, in the order they happened: a diff
// sits between the activity either side of it, and nothing is summarized away.
describe('a file edit among ordinary activity', () => {
  it('stays in place between the rows around it, with no run summary', async () => {
    const { container } = render(<GroupHarness message={editBetweenRunsMessage()} />)

    await waitFor(() => expect(container.querySelector('[data-tool-row][data-file-edit]')).not.toBeNull())

    const rows = [...container.querySelectorAll('[data-tool-row]')]
    const edit = rows.findIndex(row => row.hasAttribute('data-file-edit'))

    expect(container.querySelector('[data-tool-summary]')).toBeNull()
    expect(edit).toBeGreaterThan(0)
    expect(edit).toBeLessThan(rows.length - 1)
  })
})

describe('live tool run', () => {
  it('lists every call as its own row, with no summary or one-line ticker', async () => {
    const { container } = render(<GroupHarness message={betweenSequentialCallsMessage()} />)

    await waitFor(() => expect(container.querySelectorAll('[data-tool-row]').length).toBeGreaterThan(1))
    expect(container.querySelector('[data-tool-summary]')).toBeNull()
    expect(container.querySelector('[data-tool-ticker]')).toBeNull()
  })

  it('renames a skill row when its identifying arguments arrive late', async () => {
    const message = groupedPendingMessage()
    const first = { ...message.content[0], toolName: 'skill_view', args: {}, result: { success: true } }

    const { container, rerender } = render(
      <GroupHarness message={{ ...message, content: [first, message.content[1]] } as ThreadMessage} />
    )

    const row = () => container.querySelector('[data-tool-row]')?.textContent
    await waitFor(() => expect(row()).toContain('Loaded skill'))
    const named = { ...first, args: { name: 'research-notes' } }
    rerender(<GroupHarness message={{ ...message, content: [named, message.content[1]] } as ThreadMessage} />)
    await waitFor(() => expect(row()).toContain('research-notes'))
  })
})

// A run whose calls never resolved used to read as live forever, which stranded
// it in the present tense and — because a live run withholds its toggle — left
// it permanently expanded with no way to collapse it.
describe('tool run left unresolved in a record', () => {
  it('settles with the turn rather than narrating work that stopped', async () => {
    const { container } = render(<RecordHarness message={abandonedRunMessage()} />)

    expect(await screen.findByText('Explored 2 files')).toBeTruthy()
    expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(0)
    expect(container.querySelector('[data-tool-summary] button[aria-expanded]')).not.toBeNull()
  })

  it('settles once the agent moves on, even mid-turn', async () => {
    const { container } = render(<RecordHarness message={movedOnMessage()} />)

    expect(await screen.findByText('Explored 2 files')).toBeTruthy()
    expect(container.querySelector('[data-tool-summary] button[aria-expanded]')).not.toBeNull()
  })
})

describe('flat tool list approval surfacing', () => {
  it('keeps the approval visible in the same host when tool rows arrive', async () => {
    setApprovalRequest({ command: 'rm -rf /tmp/x', description: 'dangerous command', sessionId: 'sess-1' })
    const message = groupedPendingMessage()
    assert(message.role === 'assistant')

    const { container, rerender } = render(
      <GroupHarness message={{ ...message, content: [{ type: 'text', text: 'Waiting for approval.' }] }} />
    )

    const run = await screen.findByRole('button', { name: /Run/ })
    const host = run.closest('[data-approval-stack]')
    expect(host).not.toBeNull()
    expect(host?.parentElement?.getAttribute('data-slot')).toBe('aui_thread-content')
    expect(host?.closest('[hidden], [inert], [data-tool-row], [data-tool-group]')).toBeNull()

    rerender(<GroupHarness message={message} />)

    await waitFor(() => {
      expect(container.querySelector('[data-approval-stack]')).toBe(host)
      expect(screen.getByRole('button', { name: /Run/ })).toBe(run)
      expect(run.closest('[hidden], [inert]')).toBeNull()
      expect(screen.getByRole('button', { name: /Reject/ })).toBeTruthy()
    })
  })

  it('keeps a dismissed row hidden after a remount (virtualization)', async () => {
    // The thread virtualizes, so a row's component unmounts/remounts as it
    // scrolls. Dismissal must persist across that — component-local state would
    // forget it and the row would pop back. Simulate the remount by unmounting
    // and rendering the same message fresh.
    const first = render(<GroupHarness message={completedOnlyMessage()} />)

    fireEvent.click(await screen.findByLabelText('Dismiss'))

    await waitFor(() => {
      expect(screen.queryByLabelText('Dismiss')).toBeNull()
    })

    first.unmount()

    render(<GroupHarness message={completedOnlyMessage()} />)

    // The row is the only thing this message renders, so staying dismissed
    // means nothing comes back — including its dismiss control.
    await waitFor(() => {
      expect(screen.queryByLabelText('Dismiss')).toBeNull()
    })
  })

  it('does not show dismiss for pending tool rows', async () => {
    const { container } = render(<GroupHarness message={pendingOnlyMessage()} />)

    await waitFor(() => {
      expect(container.querySelectorAll('[data-slot="tool-block"]').length).toBeGreaterThan(0)
    })

    expect(screen.queryByLabelText('Dismiss')).toBeNull()
  })
})

describe('tool lifecycle timestamps', () => {
  it('shows the precise call and completion times on a settled tool row', async () => {
    const { container } = render(<GroupHarness message={completedOnlyMessage()} />)

    await screen.findByText(/Read/)

    const timestamps = Array.from(container.querySelectorAll('[data-slot="timeline-timestamp"]')).map(node =>
      node.textContent?.trim()
    )

    const startedAt = createdAt.getTime() / 1000 + 10.125

    expect(timestamps).toContain(formatTimelineRange(startedAt, createdAt.getTime() / 1000 + 12.875))
  })

  it('shows the full lifecycle range when a record collapses settled calls', async () => {
    const { container } = render(<RecordHarness message={settledRunMessage()} />)

    await waitFor(() => expect(container.querySelector('[data-tool-summary]')).toBeTruthy())

    const timestamps = Array.from(container.querySelectorAll('[data-slot="timeline-timestamp"]')).map(node =>
      node.textContent?.trim()
    )

    expect(timestamps).toContain(
      formatTimelineRange(createdAt.getTime() / 1000 + 20, createdAt.getTime() / 1000 + 23.5)
    )
  })
})

describe('tool-group grid track containment', () => {
  afterEach(() => {
    $shellChoice.set(null)
  })

  it('constrains a multi-step group, its summary and step-list grids to a single minmax(0, 1fr) track', async () => {
    for (const [label, portal] of [
      ['portal', true],
      ['classic', false]
    ] as const) {
      $shellChoice.set(portal)
      $toolDisclosureStates.set({})

      // A chat's live work log: the group and its rows, always in flow.
      const chat = render(<GroupHarness message={groupedPendingMessage()} />)

      await waitFor(() => expect(chat.container.querySelector('[data-tool-steps]')).not.toBeNull())
      expect(
        chat.container.querySelector('[data-tool-group]')?.classList.contains('grid-cols-1'),
        `${label}: [data-tool-group] needs grid-cols-1`
      ).toBe(true)
      expect(
        chat.container.querySelector('[data-tool-steps]')?.classList.contains('grid-cols-1'),
        `${label}: [data-tool-steps] needs grid-cols-1`
      ).toBe(true)
      chat.unmount()

      // A record's summary line and the step list it opens onto.
      const record = render(<RecordHarness message={settledRunMessage()} />)

      await waitFor(() => expect(record.container.querySelector('[data-tool-summary]')).not.toBeNull())
      expect(
        record.container.querySelector('[data-tool-summary]')?.classList.contains('min-w-0'),
        `${label}: [data-tool-summary] needs min-w-0`
      ).toBe(true)
      fireEvent.click(record.container.querySelector('[data-tool-summary] button[aria-expanded]') as HTMLButtonElement)
      await waitFor(() => expect(record.container.querySelector('[data-tool-steps]')).not.toBeNull())
      expect(
        record.container.querySelector('[data-tool-steps]')?.classList.contains('grid-cols-1'),
        `${label}: record [data-tool-steps] needs grid-cols-1`
      ).toBe(true)
      record.unmount()
    }
  })

  it('constrains expanded tool bodies and search-result lists to a single column track', async () => {
    const searchMessage = {
      id: 'assistant-search-grid',
      role: 'assistant',
      content: [
        {
          type: 'tool-call',
          toolCallId: 'search-grid-1',
          toolName: 'web_search',
          args: { query: 'grid containment' },
          argsText: '{}',
          result: {
            results: [
              {
                title: 'https://docs.example.invalid/reference/long-unbroken-segment',
                url: 'https://docs.example.invalid/reference/long-unbroken-segment',
                snippet: 'Specification summary'
              }
            ]
          }
        }
      ],
      status: { type: 'complete', reason: 'stop' },
      createdAt,
      metadata: {
        unstable_state: null,
        unstable_annotations: [],
        unstable_data: [],
        steps: [],
        custom: {}
      }
    } as unknown as ThreadMessage

    const { container } = render(<GroupHarness message={searchMessage} />)
    const toggle = await waitFor(() => {
      const btn = container.querySelector('[data-tool-row] button[aria-expanded="false"]')
      expect(btn).not.toBeNull()

      return btn as HTMLButtonElement
    })

    fireEvent.click(toggle)

    await waitFor(() => expect(container.querySelector('[data-tool-open] ol > li')).not.toBeNull())

    const body = container.querySelector('[data-slot="tool-entry-body"]')
    const list = container.querySelector('[data-tool-open] ol')
    const item = container.querySelector('[data-tool-open] ol > li')

    expect(body?.classList.contains('grid-cols-1')).toBe(true)
    expect(list?.classList.contains('grid-cols-1')).toBe(true)
    expect(item?.classList.contains('grid-cols-1')).toBe(true)
  })
})

// HADESK-597: a collapsed live run hides its child rows, so the summary line
// must keep a motion cue; open, the running child command owns the spinner and
// the summary line rests.
describe('live run summary motion cue', () => {
  afterEach(() => {
    $shellChoice.set(null)
  })

  it('keeps the spinner while collapsed and rests it once the child row is visible', async () => {
    $shellChoice.set(true)
    $toolDisclosureStates.set({})

    const { container } = render(<RecordHarness message={groupedPendingMessage()} />)

    await waitFor(() => expect(container.querySelector('[data-tool-summary]')).not.toBeNull())
    expect(container.querySelector('[data-tool-summary] .glyph-spinner')).not.toBeNull()

    fireEvent.click(container.querySelector('[data-tool-summary] button[aria-expanded]') as HTMLButtonElement)

    await waitFor(() => expect(container.querySelector('[data-tool-steps] [data-tool-row]')).not.toBeNull())

    expect(container.querySelector('[data-tool-summary] .glyph-spinner')).toBeNull()
    expect(container.querySelector('[data-tool-steps] .glyph-spinner')).not.toBeNull()
  })
})

describe('live chat tool run trail behavior', () => {
  afterEach(() => {
    $toolDisclosureStates.set({})
  })

  it('keeps the trail active while text streams after a multi-step run until the turn settles', async () => {
    const streamingWithText = {
      id: 'assistant-trail-text',
      role: 'assistant' as const,
      content: [
        {
          type: 'tool-call' as const,
          toolCallId: 'trail-1',
          toolName: 'read_file',
          args: { path: 'a.ts' },
          argsText: '{"path":"a.ts"}',
          result: { content: 'a' }
        },
        {
          type: 'tool-call' as const,
          toolCallId: 'trail-2',
          toolName: 'read_file',
          args: { path: 'b.ts' },
          argsText: '{"path":"b.ts"}',
          result: { content: 'b' }
        },
        {
          type: 'text' as const,
          text: 'Streaming the answer now...'
        }
      ],
      status: { type: 'running' as const },
      createdAt: new Date('2026-04-01T12:00:00Z'),
      metadata: { unstable_state: null, unstable_annotations: [], unstable_data: [], steps: [], custom: {} }
    }

    const { container, rerender } = render(<GroupHarness message={streamingWithText} />)

    await waitFor(() => expect(container.querySelector('[data-tool-trail]')).not.toBeNull())

    rerender(
      <GroupHarness
        message={{
          ...streamingWithText,
          status: { type: 'complete' as const, reason: 'stop' as const }
        }}
      />
    )

    await waitFor(() => expect(container.querySelector('[data-tool-trail]')).toBeNull())
  })

  it('disables the trail when an auto-opened inline diff is present and restores it when closed', async () => {
    const diffMessage: ThreadMessage = {
      id: 'assistant-trail-diff',
      role: 'assistant' as const,
      content: [
        {
          type: 'tool-call' as const,
          toolCallId: 'diff-1',
          toolName: 'skill_manage',
          args: { action: 'patch', name: 'demo' },
          argsText: '{}',
          result: { diff: '--- a/SKILL.md\n+++ b/SKILL.md\n@@ -1 +1 @@\n-old\n+new\n' }
        },
        {
          type: 'tool-call' as const,
          toolCallId: 'diff-2',
          toolName: 'terminal',
          args: { command: 'echo ok' },
          argsText: '{}',
          result: { output: 'ok', exit_code: 0 }
        }
      ],
      status: { type: 'running' as const },
      createdAt: new Date('2026-04-01T12:00:00Z'),
      metadata: { unstable_state: null, unstable_annotations: [], unstable_data: [], steps: [], custom: {} }
    }

    const { container } = render(<GroupHarness message={diffMessage} />)

    await waitFor(() => expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(2))
    expect(container.querySelector('[data-tool-trail]')).toBeNull()

    const diffToggle = container.querySelector('[data-tool-row] button[aria-expanded="true"]') as HTMLButtonElement

    expect(diffToggle).not.toBeNull()
    fireEvent.click(diffToggle)

    await waitFor(() => expect(container.querySelector('[data-tool-trail]')).not.toBeNull())
  })

  it('disables the trail when an earlier parallel call outside the 2-row window is still running', async () => {
    const parallelMessage: ThreadMessage = {
      id: 'assistant-trail-parallel',
      role: 'assistant' as const,
      content: [
        {
          type: 'tool-call' as const,
          toolCallId: 'par-1',
          toolName: 'terminal',
          args: { command: 'sleep 10' },
          argsText: '{}'
        },
        {
          type: 'tool-call' as const,
          toolCallId: 'par-2',
          toolName: 'read_file',
          args: { path: 'x.ts' },
          argsText: '{}',
          result: { content: 'x' }
        },
        {
          type: 'tool-call' as const,
          toolCallId: 'par-3',
          toolName: 'read_file',
          args: { path: 'y.ts' },
          argsText: '{}',
          result: { content: 'y' }
        }
      ],
      status: { type: 'running' as const },
      createdAt: new Date('2026-04-01T12:00:00Z'),
      metadata: { unstable_state: null, unstable_annotations: [], unstable_data: [], steps: [], custom: {} }
    }

    const { container } = render(<GroupHarness message={parallelMessage} />)

    await waitFor(() => expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(3))
    expect(container.querySelector('[data-tool-trail]')).toBeNull()
  })

  it('disables the trail when a terminal command fails via result.exit_code or an earlier of 2 parallel calls is still running', async () => {
    const failedResultMessage: ThreadMessage = {
      id: 'assistant-trail-exit-code',
      role: 'assistant' as const,
      content: [
        {
          type: 'tool-call' as const,
          toolCallId: 'fail-1',
          toolName: 'terminal',
          args: { command: 'false' },
          argsText: '{}',
          result: { error: null, exit_code: 1, output: 'failed' }
        },
        {
          type: 'tool-call' as const,
          toolCallId: 'fail-2',
          toolName: 'read_file',
          args: { path: 'x.ts' },
          argsText: '{}',
          result: { content: 'x' }
        }
      ],
      status: { type: 'running' as const },
      createdAt: new Date('2026-04-01T12:00:00Z'),
      metadata: { unstable_state: null, unstable_annotations: [], unstable_data: [], steps: [], custom: {} }
    }

    const failedView = render(<GroupHarness message={failedResultMessage} />)

    await waitFor(() => expect(failedView.container.querySelectorAll('[data-tool-row]')).toHaveLength(2))
    expect(failedView.container.querySelector('[data-tool-trail]')).toBeNull()
    failedView.unmount()

    const twoParallelMessage: ThreadMessage = {
      id: 'assistant-trail-two-parallel',
      role: 'assistant' as const,
      content: [
        {
          type: 'tool-call' as const,
          toolCallId: 'two-par-1',
          toolName: 'terminal',
          args: { command: 'sleep 5' },
          argsText: '{}'
        },
        {
          type: 'tool-call' as const,
          toolCallId: 'two-par-2',
          toolName: 'read_file',
          args: { path: 'y.ts' },
          argsText: '{}',
          result: { content: 'y' }
        }
      ],
      status: { type: 'running' as const },
      createdAt: new Date('2026-04-01T12:00:00Z'),
      metadata: { unstable_state: null, unstable_annotations: [], unstable_data: [], steps: [], custom: {} }
    }

    const parallelView = render(<GroupHarness message={twoParallelMessage} />)

    await waitFor(() => expect(parallelView.container.querySelectorAll('[data-tool-row]')).toHaveLength(2))
    expect(parallelView.container.querySelector('[data-tool-trail]')).toBeNull()
  })
})
