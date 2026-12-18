import { AssistantRuntimeProvider, type ThreadMessage } from '@assistant-ui/react'
import { act, cleanup, render, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { getLatestSessionMessages } from '@/api/sessions'
import { useRuntimeMessageRepository } from '@/app/chat/runtime-repository'
import { renderMessageStream } from '@/app/session/hooks/use-message-stream/test-harness'
import { graftTranscriptPage } from '@/app/session/hooks/use-session-actions/resume-barrier-reread'
import type { ChatMessage } from '@/lib/chat-messages'
import { createClientSessionState } from '@/lib/chat-runtime'
import { useIncrementalExternalStoreRuntime } from '@/lib/incremental-external-store-runtime'
import type { SessionMessage } from '@/types/hermes'

import { stubThreadEnvironment } from '../test-utils'

import { Thread } from '.'

const stored = 'fixture-session'
const owner = { connectionId: 'local', profile: 'default' }
const reportId = 'a'.repeat(32)
const admission = 'b'.repeat(32)
const href = 'https://example.com/report?q=one#summary'
const body = [
  '**Sample summary**', '', '- Alpha', '- Beta', '', `[Source](${href})`,
  '', '[Local](./unresolved.md)', '', '![Remote image](https://example.com/image.png)'
].join('\n')

function Transcript({ messages }: { messages: ChatMessage[] }) {
  const messageRepository = useRuntimeMessageRepository(messages)
  const runtime = useIncrementalExternalStoreRuntime<ThreadMessage>({
    messageRepository,
    isRunning: false,
    onNew: async () => {}
  })

  return <AssistantRuntimeProvider runtime={runtime}><Thread /></AssistantRuntimeProvider>
}

function row(id: number, extra: Partial<SessionMessage> = {}): SessionMessage {
  return { content: body, id, role: 'user', timestamp: 1_780_000_000 + id, ...extra }
}

const internal = { display_kind: 'internal_notification' } as const

async function loadHistory(messages: SessionMessage[]) {
  const api = vi.fn(async () => ({ messages, session_id: stored }))
  vi.stubGlobal('hermesDesktop', { api })
  const response = await getLatestSessionMessages(stored, owner)
  expect(api).toHaveBeenCalledWith(expect.objectContaining({
    path: expect.stringContaining(`/api/sessions/${stored}/messages?`)
  }))
  return (await graftTranscriptPage(response, [], stored, owner)).snapshot
}

async function assertReport(container: HTMLElement) {
  const report = container.querySelector<HTMLElement>('[data-slot="aui_cron-report"]')
  expect(report).not.toBeNull()
  if (!report) { throw new Error('Missing cron report row') }
  const scope = within(report)
  await waitFor(() => expect(report.querySelector('strong, [data-streamdown="strong"]')?.textContent).toBe('Sample summary'))
  expect(scope.getAllByRole('listitem').map(node => node.textContent)).toEqual(['Alpha', 'Beta'])
  const link = scope.getByRole('link', { name: 'Source' })
  expect(link.getAttribute('href')).toBe(href)
  expect(link.getAttribute('rel')).toBe('noopener noreferrer')
  expect(scope.queryByRole('link', { name: 'Local' })).toBeNull()
  expect(report.querySelector('img')).toBeNull()
  expect(scope.queryByRole('button')).toBeNull()
  expect(report.closest('[data-role="user"], [data-role="assistant"], [data-slot="aui_user-bubble-actions"]')).toBeNull()
  expect(report.querySelector('[data-slot="aui_msg-actions"], [data-slot="aui_user-message-root"]')).toBeNull()
}

beforeEach(() => {
  stubThreadEnvironment()
  document.documentElement.dataset.hermesDesktopHost = 'browser'
})

afterEach(() => {
  cleanup()
  delete document.documentElement.dataset.hermesDesktopHost
  vi.unstubAllGlobals()
})

it.each([false, true])('renders a report from the normal REST history (%s serialized)', async serialized => {
  const metadata = { cron_report: reportId, completion_admission: admission }
  const messages = await loadHistory([row(1, {
    ...internal, display_metadata: serialized ? JSON.stringify(metadata) : metadata as SessionMessage['display_metadata']
  })])
  expect(messages[0]?.role).toBe('user')
  const { container } = render(<Transcript messages={messages} />)
  await assertReport(container)
})

it('keeps identical ordinary user text and unmarked, malformed or wrongly typed rows in the existing UI', async () => {
  const messages = await loadHistory([
    row(1),
    row(2, { ...internal, display_metadata: { display_text: 'An unrelated notification' } }),
    row(3, { ...internal, display_metadata: JSON.stringify({ completion_admission: admission }) }),
    row(4, { ...internal, display_metadata: JSON.stringify({ cron_report: true }) }),
    row(5, { ...internal, display_metadata: JSON.stringify({ cron_report: 'invalid' }) }),
    row(6, { ...internal, display_metadata: '{' }),
    row(7, { display_metadata: JSON.stringify({ cron_report: reportId, completion_admission: admission }) })
  ])
  const { container } = render(<Transcript messages={messages} />)
  await waitFor(() => {
    expect(container.querySelector('[data-slot="aui_cron-report"]')).toBeNull()
    const bubbles = [...container.querySelectorAll('[data-slot="aui_user-bubble-actions"]')]
    expect(bubbles).toHaveLength(7)
    expect(bubbles.every(bubble => bubble.textContent?.includes('**Sample summary**'))).toBe(true)
  })
})

it('applies the existing live report frame without an admission field and keeps one durable row on replay', async () => {
  const runtime = 'fixture-runtime'
  const stream = renderMessageStream(runtime)
  stream.states.set(runtime, {
    ...createClientSessionState(),
    storedSessionId: stored,
    transcriptOwner: owner
  })
  const send = (id: string, rowId: number) => act(() => stream.handleEvent({
    connectionId: owner.connectionId,
    profile: owner.profile,
    session_id: runtime,
    type: 'session.info',
    payload: { stored_session_id: stored, cron_report: { id, row_id: rowId, content: body, timestamp: 1_780_000_000 } }
  }))
  send('invalid', 40)
  expect(stream.state().messages).toHaveLength(0)
  send(reportId, 42)
  send(reportId, 42)
  const { messages } = stream.state()
  expect(messages.map(message => [message.role, message.rowId])).toEqual([['user', 42]])
  const { container } = render(<Transcript messages={messages} />)
  await assertReport(container)
})
