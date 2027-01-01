import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import type { ComponentProps, ReactNode } from 'react'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

vi.mock('@hermes/plugin-sdk', async () => {
  const { Streamdown } = await import('streamdown')
  const { en } = await import('@/i18n/en')
  const { relativeTime } = await import('@/lib/time')

  // The shell's shared message renderer; media marks whether MEDIA: paths would resolve locally.
  // Like the shell, it applies decorateText to the paragraph-level containers' Markdown children.
  const MessageTextContent = ({ decorateText, media = true, previewOnly = false, text }: {
    decorateText?: (children: ReactNode) => ReactNode
    media?: boolean
    previewOnly?: boolean
    text: string
  }) => {
    const components = decorateText ? {
      p: ({ children, ...props }: ComponentProps<'p'>) => <p {...props}>{decorateText(children)}</p>,
      li: ({ children, ...props }: ComponentProps<'li'>) => <li {...props}>{decorateText(children)}</li>,
      td: ({ children, ...props }: ComponentProps<'td'>) => <td {...props}>{decorateText(children)}</td>
    } : undefined

    return <div data-media={String(media)} data-preview-only={String(previewOnly)} data-testid="message-text"><Streamdown components={components}>{text}</Streamdown></div>
  }

  // The real one-to-one tool rows, so a group reply's tool record renders as a chat's would.
  const { ToolRecordRows } = await import('@/components/assistant-ui/tool/record-rows')

  return { ...await (await import('./group-test-utils')).pluginSdkMock({}), MessageTextContent, Streamdown, ToolRecordRows, relativeTime, useI18n: () => ({ locale: 'en', t: en }),
    Button: (props: ComponentProps<'button'>) => <button {...props} />,
    Codicon: () => <span />, Tip: ({ children }: { children: ReactNode }) => <>{children}</> }
})
// The on-demand full-output fetch behind a tool row's "Show all" and Copy.
const getSessionMessage = vi.hoisted(() => vi.fn())
vi.mock('@/api/sessions', async importOriginal => ({ ...await importOriginal<Record<string, unknown>>(), getSessionMessage }))
vi.mock('./canonical-group-labels', async () => {
  const { CANONICAL_GROUP_LOCALES } = await import('./canonical-group-locales')

  return { useCanonicalGroupLabels: () => ({ ...CANONICAL_GROUP_LOCALES.en, download: 'Download' }) }
})

import { AssistantRuntimeProvider, MessagePrimitive, type ThreadMessage, ThreadPrimitive, useExternalStoreRuntime } from '@assistant-ui/react'
import { useMemo } from 'react'

import { stubThreadEnvironment, stubThreadViewportSize } from '@/components/assistant-ui/test-utils'
import { ToolFallback, ToolGroupSlot, ToolRecordViewContext } from '@/components/assistant-ui/tool/fallback'
import { setInterfaceMode } from '@/store/interface-mode'
import { clearAllPrompts, setApprovalRequest } from '@/store/prompts'
import { $activeSessionId, $selectedStoredSessionId } from '@/store/session'
import { $portalShell, $shellChoice } from '@/store/shell-variant'
import { clearToolOutputExpansions } from '@/store/tool-output-expansion'
import { setToolViewMode } from '@/store/tool-view'

import { CanonicalGroupHistory } from './canonical-group-history'
import type { CanonicalGroupEvent } from './canonical-group-history'
import { $lastRoster } from './data'

const binding = { connectionId: 'local', profile: 'reviewer', roomId: 'room-one' }

afterEach(() => {
  cleanup()
  $lastRoster.set([])
})

// groups.log returns actor.kind/id and Unix-second created_at, including on replay.
it('renders the canonical log actors, timestamps and Markdown without transport markers', () => {
  const events = [
    { seq: 1, kind: 'message.user', actor: { kind: 'user', id: 'uid:42', display_name: 'Morgan' },
      created_at: 1792152000, payload: { text: 'Please **review** this.' } },
    { seq: 2, kind: 'message.member', actor: { kind: 'member', id: 'helper', display_name: 'Historical Helper' },
      created_at: 1792152001, payload: { text: '**Done**' } },
    { seq: 3, kind: 'message.member', actor: { kind: 'member', id: 'reviewer' },
      created_at: 1792152002, payload: { text: 'Checked.' } },
    { seq: 4, kind: 'message.member', actor: { kind: 'member', id: 'departed-bot' },
      created_at: 1792152003, payload: { text: 'Earlier reply.' } },
    { seq: 5, kind: 'turn.settled', actor: { kind: 'gateway', id: 'owner' },
      created_at: 1792152004, payload: {} }
  ]

  const members = [
    { member_id: 'helper', profile: 'helper', handle: 'helper', display_name: 'Renamed Helper' },
    { member_id: 'reviewer', profile: 'reviewer', handle: 'review', display_name: 'Code Reviewer' }
  ]

  const { container } = render(<CanonicalGroupHistory binding={binding} events={events} members={members} />)

  expect([...container.querySelectorAll('[data-room-message] [data-selectable-text]')].map(node => node.getAttribute('dir'))).toEqual(['ltr', 'ltr', 'ltr', 'ltr'])
  expect(screen.getByText('Morgan')).toBeTruthy()
  expect(screen.getByText('Historical Helper')).toBeTruthy()
  expect(screen.getByText('Code Reviewer')).toBeTruthy()
  expect(screen.getByText('departed-bot')).toBeTruthy()
  expect(screen.queryByText('Renamed Helper')).toBeNull()
  expect(screen.getByText('Done').getAttribute('data-streamdown')).toBe('strong')
  expect(screen.getByText('review').getAttribute('data-streamdown')).toBe('strong')
  expect(screen.queryByText('turn.settled')).toBeNull()
  // Room text goes through the shared renderer, never resolving MEDIA: paths on this gateway.
  expect(screen.getAllByTestId('message-text').map(node => node.dataset.media)).toEqual(['false', 'false', 'false', 'false'])
  // Its images, file links and directive cards stay inert too.
  expect(screen.getAllByTestId('message-text').map(node => node.dataset.previewOnly)).toEqual(['true', 'true', 'true', 'true'])
  expect([...container.querySelectorAll('time')].map(node => node.dateTime)).toEqual(
    events.slice(0, 4).map(event => new Date(event.created_at * 1000).toISOString())
  )
  expect([...container.querySelectorAll('time')].every(node => node.textContent)).toBe(true)
})

it('colours **@handle** Markdown under the agent\'s display name and keeps code and link mentions literal', () => {
  const events = [
    { seq: 1, kind: 'message.user', actor: { kind: 'user', id: 'desktop' },
      created_at: 1792152000, payload: { text: 'Ask **@review** here, but not `@review` or [@review](https://example.test).' } }
  ]
  const members = [{ member_id: 'reviewer', profile: 'reviewer', handle: 'review', display_name: 'Saved Label' }]
  $lastRoster.set([{ name: 'reviewer', ui_meta: { 'hermes-bots': { title: 'Code Reviewer' } } }])
  const { container } = render(<CanonicalGroupHistory binding={binding} events={events} members={members} />)

  // Streamdown renders **strong** through its MarkdownStrong component; the mention walker must descend into it.
  const nested = container.querySelector('[data-streamdown="strong"] [data-ref="agent"]')
  expect(nested?.textContent).toBe('@Code Reviewer')
  expect(nested?.getAttribute('title')).toContain('@review')
  // The emphasized mention is the only reference: the code span and the link keep their text literal.
  expect(container.querySelectorAll('[data-ref]')).toHaveLength(1)
  const code = container.querySelector('code')
  expect(code?.textContent).toBe('@review')
  expect(code?.querySelector('[data-ref]')).toBeNull()
  const link = container.querySelector('[data-streamdown="link"]')
  expect(link?.textContent).toBe('@review')
  expect(link?.querySelector('[data-ref]')).toBeNull()
})

it('keeps attachment-only messages and rows without optional display metadata readable', () => {
  const events = [
    { seq: 1, room_id: binding.roomId, event_id: 'file-event', kind: 'message.member',
      actor: { kind: 'member', id: 'bare-bot' }, created_at: 0,
      payload: { attachments: [{ attachment_id: 'att_00000000000000000000000000000001', kind: 'file', name: 'notes.txt', mime: 'text/plain' }] } },
    { seq: 2, kind: 'message.user', actor: { kind: 'user', id: 'desktop' }, payload: { text: 'Older message' } },
    { seq: 3, kind: 'message.member', actor: { kind: 'member', id: 'helper' }, created_at: Number.NaN,
      payload: { text: 'Missing clock' } },
    { seq: 4, kind: 'message.user', actor: { kind: 'user', id: 'helper' }, payload: { text: 'Different principal' } }
  ]

  const members = [{ member_id: 'helper', profile: 'helper', handle: 'bot-handle' }]
  const { container } = render(<CanonicalGroupHistory binding={binding} events={events} members={members} />)

  expect(screen.getByText('bare-bot')).toBeTruthy()
  expect(screen.getByText('notes.txt')).toBeTruthy()
  expect(screen.getByText('Older message')).toBeTruthy()
  expect(screen.getByText('Missing clock')).toBeTruthy()
  expect(screen.getByText('bot-handle')).toBeTruthy()
  expect(screen.getByText('helper')).toBeTruthy()
  expect(container.querySelector('time')?.dateTime).toBe(new Date(0).toISOString())
  expect(container.querySelectorAll('time')).toHaveLength(1)
  expect(screen.getByRole('button', { name: 'Download' })).toBeTruthy()
})

it('keeps failed, cancelled, deferred and unavailable work visible without printing transport markers', () => {
  const events = [
    { seq: 1, kind: 'turn.failed', payload: { member_id: 'helper', error: 'Provider timed out' } },
    { seq: 2, kind: 'turn.cancelled', payload: { member_id: 'helper', reason: 'Stopped by the operator' } },
    { seq: 3, kind: 'turn.deferred', payload: { member_id: 'helper', reason: 'Waiting for the owner' } },
    { seq: 4, kind: 'member.unavailable', payload: { member_id: 'helper', reason: 'Connection unavailable' } },
    { seq: 5, kind: 'turn.settled', payload: {} },
    { seq: 6, kind: 'turn.started', payload: {} },
    { seq: 7, kind: 'constructor', payload: {} },
    { seq: 8, kind: 'room.stop_requested', payload: {} },
    { seq: 9, kind: 'room.disbanded', payload: {} },
    { seq: 10, kind: 'authority.lost', payload: {} },
    { seq: 11, kind: 'room.activity', payload: { status: 'bounded', reason_code: 'max_rounds' } },
    { seq: 12, kind: 'room.activity', payload: { status: 'settled', reason_code: 'settled' } }
  ]

  const members = [{ member_id: 'helper', profile: 'helper', handle: 'helper', display_name: 'Code Helper' }]
  const { container } = render(<CanonicalGroupHistory binding={binding} events={events} members={members} />)

  for (const label of ['Turn failed', 'Turn cancelled', 'Turn deferred', 'Member unavailable',
    'Stop requested', 'Group disbanded', 'Group ownership changed', 'Group work limit reached']) {
    expect(screen.getByText(label)).toBeTruthy()
  }

  for (const detail of ['Provider timed out', 'Stopped by the operator', 'Waiting for the owner', 'Connection unavailable']) {
    expect(container.textContent).toContain(detail)
  }

  expect(screen.getAllByText('Code Helper')).toHaveLength(4)
  expect(screen.getByText('Stop requested').parentElement?.textContent).toBe('Stop requested')
  expect(container.textContent).not.toMatch(/turn\.(settled|started)|constructor/)
})

it.each([null, '1792152000', 1e20])('omits an invalid event timestamp (%s) without losing its message', createdAt => {
  const event = { seq: 1, kind: 'message.user', created_at: createdAt, payload: { text: 'Still readable' } } as unknown as CanonicalGroupEvent
  const { container } = render(<CanonicalGroupHistory binding={binding} events={[event]} />)

  expect(screen.getByText('Still readable')).toBeTruthy()
  expect(container.querySelector('time')).toBeNull()
})

it.each(['member turn cancelled', 'Stopped by the operator'])('keeps only useful cancellation detail: %s', reason => {
  const { container } = render(<CanonicalGroupHistory binding={binding} events={[
    { seq: 1, kind: 'turn.cancelled', payload: { reason } }
  ]} />)

  expect(container.textContent).toBe(reason === 'member turn cancelled' ? 'Turn cancelled' : `Turn cancelled: ${reason}`)
})

it('shows a bot with its avatar, name and @handle, and the user without an avatar', () => {
  const events: CanonicalGroupEvent[] = [
    { seq: 1, kind: 'message.user', actor: { kind: 'user', id: 'desktop' }, payload: { text: 'Hey @ops check this' }, created_at: 1700000000 },
    { seq: 2, kind: 'message.member', actor: { kind: 'member', id: 'm1' }, payload: { text: 'On it @user' }, created_at: 1700000010 }
  ]
  const members = [{ member_id: 'm1', profile: 'ops', handle: 'ops', display_name: 'Ops Bot' }]
  const { container } = render(
    <CanonicalGroupHistory avatarFor={(name, size) => <span data-avatar={`${name}:${size}`} />} binding={binding} events={events} members={members} />
  )

  const userRow = container.querySelector('[data-room-message="user"]') as HTMLElement
  const botRow = container.querySelector('[data-room-message="member"]') as HTMLElement

  expect(userRow.querySelector('[data-avatar]')).toBeNull()

  expect(botRow.querySelector('[data-avatar="ops:28"]')).not.toBeNull()
  expect(botRow.textContent).toContain('Ops Bot')
  expect(botRow.textContent).toContain('@ops')
})

describe('a reply\'s tool record', () => {
  const reply = { seq: 2, event_id: 'dmessage:1', room_id: 'room-one', kind: 'message.member', actor: { kind: 'member', id: 'reviewer' },
    created_at: 1792152001, payload: { text: 'Checked the notes.' } }

  // Exactly what the gateway publishes: which tools ran, the outcome and the duration, nothing argument-derived.
  const record = { seq: 3, event_id: 'dtools:1', kind: 'turn.tools', actor: { kind: 'gateway', id: 'owner' }, created_at: 1792152001,
    payload: { message_event_id: 'dmessage:1', member_id: 'reviewer', tools: [
      { name: 'read_file', status: 'ok', duration_s: 0.4 },
      { name: 'web_search', status: 'error', duration_s: 1.2 }] } }

  const members = [{ member_id: 'reviewer', profile: 'reviewer', handle: 'review', display_name: 'Code Reviewer' }]
  const toolRows = (container: HTMLElement) => [...container.querySelectorAll('[data-room-message] [data-tool-row]')]

  beforeAll(() => { stubThreadEnvironment(); stubThreadViewportSize() })
  afterEach(() => { setInterfaceMode('advanced'); $shellChoice.set(null) })

  it('shows each tool the member ran under its reply in the redesigned shell\'s Advanced mode', () => {
    $shellChoice.set(true)
    setInterfaceMode('advanced')
    const { container } = render(<CanonicalGroupHistory binding={binding} events={[reply, record]} members={members} />)
    const message = container.querySelector('[data-room-message]')!

    // The chat's own run summary, collapsed as in a one-to-one chat; opening it lists every call.
    const summary = screen.getByRole('button', { name: /Explored 1 file, searched 1 query, 1 tool call failed/ })
    expect(message.contains(summary)).toBe(true)
    fireEvent.click(summary)
    expect(toolRows(container)).toHaveLength(2)
    expect(message.textContent).toContain('Checked the notes.')
    // The record is its reply's detail, never a row of its own.
    expect(container.querySelectorAll('[data-room-message]')).toHaveLength(1)
  })

  it('keeps a log without records, Simple mode and the classic shell exactly as before', () => {
    $shellChoice.set(true)
    setInterfaceMode('advanced')
    const plain = render(<CanonicalGroupHistory binding={binding} events={[reply]} members={members} />)
    const html = plain.container.innerHTML
    expect(toolRows(plain.container)).toHaveLength(0)
    plain.unmount()

    setInterfaceMode('simple')
    const simple = render(<CanonicalGroupHistory binding={binding} events={[reply, record]} members={members} />)
    expect(simple.container.innerHTML).toBe(html)
    simple.unmount()

    $shellChoice.set(false)
    setInterfaceMode('advanced')
    expect($portalShell.get()).toBe(false)
    const classic = render(<CanonicalGroupHistory binding={binding} events={[reply, record]} members={members} />)
    expect(classic.container.innerHTML).toBe(html)
  })

  // A fresh message id per case: a row's open state persists under its message, as in a chat.
  let nextReply = 0
  const withTools = (tools: { name: string; status: string; duration_s?: number }[]) => {
    const id = `dmessage:edit-${++nextReply}`

    return [{ ...reply, event_id: id }, { ...record, payload: { ...record.payload, message_event_id: id, tools } }]
  }

  const summaryOf = (container: HTMLElement) => container.querySelector('[data-room-message] [data-tool-summary] button')

  it('shows a reply that only edited files as one plain row per edit, each counted', () => {
    $shellChoice.set(true)
    const events = withTools([{ name: 'patch', status: 'ok', duration_s: 0.2 }, { name: 'write_file', status: 'ok', duration_s: 0.3 },
      { name: 'edit_file', status: 'error', duration_s: 0.1 }])
    const { container } = render(<CanonicalGroupHistory binding={binding} events={events} members={members} />)

    const summary = summaryOf(container)
    expect(summary, 'a run summary counting every call').not.toBeNull()
    expect(summary!.textContent).toContain('3 steps')
    fireEvent.click(summary!)
    expect(toolRows(container)).toHaveLength(3)
    // The failed edit keeps its error state.
    expect(toolRows(container).filter(row => row.querySelector('.text-destructive'))).toHaveLength(1)
    // Each edit shows its duration, like any other recorded call.
    expect(toolRows(container).map(row => row.querySelector('[data-slot="tool-duration"]')?.textContent)).toEqual(['200ms', '300ms', '100ms'])
  })

  it('never offers a technical payload the record does not hold', () => {
    $shellChoice.set(true)
    setToolViewMode('technical')
    try {
      const { container } = render(<CanonicalGroupHistory binding={binding} events={withTools([{ name: 'read_file', status: 'ok', duration_s: 0.2 },
        { name: 'terminal', status: 'ok', duration_s: 0.3 }])} members={members} />)
      fireEvent.click(summaryOf(container)!)
      toolRows(container).forEach(row => row.querySelector('button') && fireEvent.click(row.querySelector('button')!))
      expect(container.querySelector('[data-room-message]')!.textContent).not.toContain('Tool payload')
    } finally {
      setToolViewMode('product')
    }
  })

  it('counts an edit beside a read in the same summary', () => {
    $shellChoice.set(true)
    const events = withTools([{ name: 'read_file', status: 'ok', duration_s: 0.2 }, { name: 'patch', status: 'ok', duration_s: 0.3 }])
    const { container } = render(<CanonicalGroupHistory binding={binding} events={events} members={members} />)

    const summary = summaryOf(container)
    expect(summary, 'a run summary counting every call').not.toBeNull()
    expect(summary!.textContent).toContain('2 steps')
    fireEvent.click(summary!)
    expect(toolRows(container)).toHaveLength(2)
  })

  it('keeps finished command rows visible while another chat waits for a command approval', () => {
    $shellChoice.set(true)
    const events = withTools([{ name: 'terminal', status: 'ok', duration_s: 0.5 }, { name: 'execute_code', status: 'ok', duration_s: 0.7 }])
    const idle = render(<CanonicalGroupHistory binding={binding} events={events} members={members} />)
    const html = idle.container.innerHTML
    idle.unmount()

    $activeSessionId.set('one-to-one-chat')
    setApprovalRequest({ command: 'ls', description: 'list files', sessionId: 'one-to-one-chat' })
    try {
      const { container } = render(<CanonicalGroupHistory binding={binding} events={events} members={members} />)
      expect(container.innerHTML).toBe(html)
      expect(container.querySelector('[data-room-message] [data-tool-group][inert]')).toBeNull()
      fireEvent.click(summaryOf(container)!)
      expect(toolRows(container)).toHaveLength(2)
    } finally {
      clearAllPrompts()
      $activeSessionId.set(null)
    }
  })

  it('labels an MCP tool by its own name, as the room publishes it without the server', () => {
    $shellChoice.set(true)
    const events = withTools([{ name: 'mcp__search_issues', status: 'ok', duration_s: 0.6 }])
    const { container } = render(<CanonicalGroupHistory binding={binding} events={events} members={members} />)

    expect(toolRows(container)).toHaveLength(1)
    expect(toolRows(container)[0].textContent).toContain('Search Issues')
  })

  it('says how many calls past the record cap were not recorded', () => {
    $shellChoice.set(true)
    const [capped, cappedRecord] = withTools([{ name: 'terminal', status: 'ok', duration_s: 0.1 }])
    const events = [capped, { ...cappedRecord, payload: { ...cappedRecord.payload, omitted: 8 } }]
    const { container } = render(<CanonicalGroupHistory binding={binding} events={events} members={members} />)

    expect(container.querySelector('[data-tool-records-omitted]')?.textContent).toBe('8 more tool calls not recorded')
    const whole = render(<CanonicalGroupHistory binding={binding} events={withTools([{ name: 'terminal', status: 'ok', duration_s: 0.1 }])} members={members} />)
    expect(whole.container.querySelector('[data-tool-records-omitted]')).toBeNull()
    expect(whole.container.textContent).not.toContain('not recorded')
  })

  // A row carrying a chat's truncated-output preview, painted as a record row (inside the record view) or as a chat's.
  const PREVIEW_CALL = { type: 'tool-call', toolCallId: 'record-preview:0', toolName: 'terminal', args: {}, argsText: '',
    result: { exit_code: 0, output: 'A'.repeat(2048) }, resultBytes: 9000, resultChars: 9000, resultRowId: 42, resultTruncated: true }
  const PREVIEW_PARTS = { ToolGroup: ToolGroupSlot, tools: { Fallback: ToolFallback } } as const
  const PREVIEW_MESSAGE = { Message: () => <MessagePrimitive.Parts components={PREVIEW_PARTS} /> }

  function PreviewRow({ recordView }: { recordView: boolean }) {
    const messages = useMemo(() => [{ id: `preview-${recordView}`, role: 'assistant', content: [PREVIEW_CALL],
      status: { type: 'complete', reason: 'stop' }, createdAt: new Date(0),
      metadata: { unstable_state: null, unstable_annotations: [], unstable_data: [], steps: [], custom: {} } } as unknown as ThreadMessage], [recordView])
    const runtime = useExternalStoreRuntime<ThreadMessage>({ messages, isRunning: false, onNew: async () => {} })

    return (
      <ToolRecordViewContext.Provider value={recordView}>
        <AssistantRuntimeProvider runtime={runtime}><ThreadPrimitive.Messages components={PREVIEW_MESSAGE} /></AssistantRuntimeProvider>
      </ToolRecordViewContext.Provider>
    )
  }

  const openRows = (container: HTMLElement) =>
    container.querySelectorAll('[data-tool-row] button[aria-expanded="false"]').forEach(button => fireEvent.click(button))

  it('never shows an output preview bar or Show all on a record row, nor fetches a full output', () => {
    $selectedStoredSessionId.set('one-to-one-chat')
    getSessionMessage.mockReset()
    try {
      // The same row in a chat offers the preview bar and Show all, so the record case below is not vacuous.
      const chat = render(<PreviewRow recordView={false} />)
      openRows(chat.container)
      expect(chat.container.querySelector('[data-slot="tool-output-preview-bar"]')).not.toBeNull()
      expect(screen.getByRole('button', { name: /show all/i })).toBeTruthy()
      chat.unmount()

      const { container } = render(<PreviewRow recordView />)
      openRows(container)
      expect(container.querySelector('[data-slot="tool-output-preview-bar"]')).toBeNull()
      expect(screen.queryByRole('button', { name: /show all/i })).toBeNull()
      screen.queryAllByRole('button', { name: /copy output/i }).forEach(button => fireEvent.click(button))
      expect(getSessionMessage).not.toHaveBeenCalled()
    } finally {
      clearToolOutputExpansions()
      $selectedStoredSessionId.set(null)
    }
  })
})
