import type { GatewayEvent } from '@hermes/shared'
import { act, cleanup, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $backgroundStatusBySession, resetBackgroundPollingGuard } from '@/store/composer-status'
import { $gateway } from '@/store/gateway'

import { type MessageStreamHarness, renderMessageStream } from './test-harness'

const SID = 'bg-event-sync-session'
const RUNNING_PROC = { command: 'tail -f app.log', session_id: 'proc-1', status: 'running' }

describe('event-driven background process sync', () => {
  let stream: MessageStreamHarness
  let request: ReturnType<typeof vi.fn>

  const emit = (event: GatewayEvent) => act(() => stream.handleEvent(event))
  const processListCalls = () => request.mock.calls.filter(([method]) => method === 'process.list').length

  beforeEach(() => {
    $backgroundStatusBySession.set({})
    resetBackgroundPollingGuard()
    request = vi.fn(async (method: string) => (method === 'process.list' ? { processes: [RUNNING_PROC] } : {}))
    $gateway.set({ request } as never)
    stream = renderMessageStream(SID)
  })

  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
    $gateway.set(null as never)
    $backgroundStatusBySession.set({})
    resetBackgroundPollingGuard()
  })

  it('refreshes background processes on process_manage and bridged tool_call completions', async () => {
    emit({
      payload: { args: { action: 'poll', session_id: 'proc-1' }, name: 'process_manage', tool_id: 't1' },
      session_id: SID,
      type: 'tool.complete'
    })

    await waitFor(() => {
      expect($backgroundStatusBySession.get()[SID]).toHaveLength(1)
    })

    $backgroundStatusBySession.set({})
    request.mockClear()

    emit({
      payload: {
        args: { calls: [{ arguments: { action: 'kill', session_id: 'proc-1' }, name: 'process_manage' }] },
        name: 'tool_call',
        tool_id: 't2'
      },
      session_id: SID,
      type: 'tool.complete'
    })

    await waitFor(() => {
      expect($backgroundStatusBySession.get()[SID]).toHaveLength(1)
    })
  })

  it('reads a bridged tool_call by its calls entry, as the backend runs it, when a legacy name is also set', async () => {
    emit({
      payload: {
        args: {
          calls: [{ arguments: { action: 'kill', session_id: 'proc-1' }, name: 'process_manage' }],
          name: 'web_search'
        },
        name: 'tool_call',
        tool_id: 't3'
      },
      session_id: SID,
      type: 'tool.complete'
    })

    await waitFor(() => {
      expect($backgroundStatusBySession.get()[SID]).toHaveLength(1)
    })
  })

  it('refreshes background processes on delegate_task and subagent.complete (handoff / child background work)', async () => {
    emit({
      payload: { name: 'delegate_task', result: { status: 'success' }, tool_id: 't-del' },
      session_id: SID,
      type: 'tool.complete'
    })

    await waitFor(() => {
      expect($backgroundStatusBySession.get()[SID]).toHaveLength(1)
    })

    $backgroundStatusBySession.set({})
    request.mockClear()

    emit({
      payload: { status: 'completed', subagent_id: 'sub-1' },
      session_id: SID,
      type: 'subagent.complete'
    })

    await waitFor(() => {
      expect($backgroundStatusBySession.get()[SID]).toHaveLength(1)
    })
  })

  it('refreshes once (throttled) when agent.terminal.output arrives for an unlisted process_id', async () => {
    emit({
      payload: { chunk: 'line 1\n', process_id: 'proc-1' },
      session_id: SID,
      type: 'agent.terminal.output'
    })
    emit({
      payload: { chunk: 'line 2\n', process_id: 'proc-1' },
      session_id: SID,
      type: 'agent.terminal.output'
    })

    await waitFor(() => {
      expect($backgroundStatusBySession.get()[SID]).toHaveLength(1)
    })
    expect(processListCalls()).toBe(1)
  })

  it('refreshes background processes at message.complete even without a prior terminal tool.complete', async () => {
    emit({ payload: {}, session_id: SID, type: 'message.start' })
    emit({ payload: { text: 'Started in background.' }, session_id: SID, type: 'message.complete' })

    await waitFor(() => {
      expect($backgroundStatusBySession.get()[SID]).toHaveLength(1)
    })
  })

  it('refreshes background processes when session.info settles a live turn after a lost message.complete', async () => {
    emit({ payload: {}, session_id: SID, type: 'message.start' })
    emit({ payload: { running: false }, session_id: SID, type: 'session.info' })

    await waitFor(() => {
      expect($backgroundStatusBySession.get()[SID]).toHaveLength(1)
    })
  })
})
