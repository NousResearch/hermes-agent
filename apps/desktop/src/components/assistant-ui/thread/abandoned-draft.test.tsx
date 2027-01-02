// A drafted call that never starts: the reply's closing frames look the same whether the call is about to run or was
// thrown away, so the row may only trust them for a moment. Real frames in, rendered row out.
import type { GatewayEvent } from '@hermes/shared'
import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { type MessageStreamHarness, renderMessageStream } from '@/app/session/hooks/use-message-stream/test-harness'
import { __resetElapsedTimerRegistryForTests } from '@/components/chat/activity-timer'
import { I18nProvider } from '@/i18n'
import { $providerWaitSessions, $thinkingSessions } from '@/store/provider-wait'
import { $activeSessionId, $turnStartedAt } from '@/store/session'
import { $draftingToolSessions } from '@/store/tool-drafting'

import { ResponseLoadingIndicator } from './status'

const SID = 'session-1'
const OTHER_SID = 'session-2'
const WRITING = 'Writing command…'

let stream: MessageStreamHarness
let row: ReturnType<typeof renderRow>

const renderRow = () =>
  render(
    <I18nProvider configClient={null} initialLocale="en">
      <ResponseLoadingIndicator />
    </I18nProvider>
  )

function emit(type: GatewayEvent['type'], payload: GatewayEvent['payload'] = {}, sessionId = SID) {
  act(() => stream.handleEvent({ payload, session_id: sessionId, type }))
}

const wait = (ms: number) => void act(() => vi.advanceTimersByTime(ms))
const label = () => row.container.querySelector('[role="status"]')?.getAttribute('aria-label')

function draftAndClose(sessionId = SID) {
  emit('tool.generating', { name: 'terminal' }, sessionId)
  wait(300)
  emit('thinking.delta', { text: '' }, sessionId)
}

describe('a drafted call that may never start', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.setSystemTime(new Date('2026-01-01T00:00:00.000Z'))
    vi.spyOn(globalThis.document, 'hasFocus').mockReturnValue(true)
    __resetElapsedTimerRegistryForTests()
    $draftingToolSessions.set({})
    $activeSessionId.set(SID)
    $turnStartedAt.set(Date.now())
    stream = renderMessageStream(SID)
    row = renderRow()
  })

  afterEach(() => {
    cleanup()
    $activeSessionId.set(null)
    $turnStartedAt.set(null)
    $draftingToolSessions.set({})
    $providerWaitSessions.set({})
    $thinkingSessions.set({})
    __resetElapsedTimerRegistryForTests()
    vi.restoreAllMocks()
    vi.useRealTimers()
  })

  it.each([
    ['the reply was cut off and is asked for again', []],
    ['the retry only reports that it is thinking', [['reasoning.started', {}]]],
    ['the text above the call was closed too', [['message.delta', { text: null }]]]
  ] as const)('stops claiming to write it when %s', (_, after) => {
    draftAndClose()
    expect(label()).toBe(WRITING)

    after.forEach(([type, payload]) => emit(type, payload))
    wait(2_100)
    expect(label()).not.toBe(WRITING)

    wait(60_000)
    expect(label()).not.toBe(WRITING)
  })

  it('keeps the label while a slow machine or hook delays the start', () => {
    draftAndClose()

    // The longest gap seen between a reply closing and its tool starting, on a loaded machine.
    wait(1_403)
    expect(label()).toBe(WRITING)

    emit('tool.start', { name: 'terminal', tool_id: 'tool-1' })
    expect(label()).not.toBe(WRITING)
  })

  it('never times out a call that is still being written', () => {
    emit('tool.generating', { name: 'terminal' })
    wait(60_000)
    expect(label()).toBe(WRITING)
  })

  it('names the retry when it writes the same tool again, inside the grace period or after it', () => {
    draftAndClose()
    wait(1_000)
    emit('tool.generating', { name: 'terminal' })
    wait(10_000)
    expect(label()).toBe(WRITING)

    emit('thinking.delta', { text: '' })
    wait(2_100)
    expect(label()).not.toBe(WRITING)

    emit('tool.generating', { name: 'terminal' })
    wait(300)
    expect(label()).toBe(WRITING)
  })

  it('starts the next turn clean', () => {
    draftAndClose()
    emit('message.complete', { text: 'Done.' })
    emit('message.start')
    emit('tool.generating', { name: 'terminal' })
    wait(10_000)
    expect(label()).toBe(WRITING)
  })

  it('leaves another chat, still writing, alone', () => {
    draftAndClose()
    emit('tool.generating', { name: 'write_file' }, OTHER_SID)
    wait(2_100)
    expect(label()).not.toBe(WRITING)

    act(() => $activeSessionId.set(OTHER_SID))
    wait(300)
    expect(label()).toBe('Preparing edit…')
  })

  it('does not revive the label when the chat is left and opened again', () => {
    draftAndClose()
    act(() => $activeSessionId.set(OTHER_SID))
    wait(5_000)
    act(() => $activeSessionId.set(SID))
    expect(label()).not.toBe(WRITING)
    wait(300)
    expect(label()).not.toBe(WRITING)

    row.unmount()
    row = renderRow()
    wait(300)
    expect(label()).not.toBe(WRITING)
  })
})
