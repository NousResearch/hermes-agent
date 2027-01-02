// @vitest-environment jsdom
import { cleanup, render } from '@testing-library/react'
import type { ComponentProps } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { __resetElapsedTimerRegistryForTests } from '@/components/chat/activity-timer'

Element.prototype.animate ??= vi.fn(() => ({ cancel: vi.fn() }) as unknown as Animation)

vi.mock('@assistant-ui/react', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  useAuiState: (select: (state: unknown) => unknown) =>
    select({ message: { id: 'msg-1', status: { type: 'running' } }, thread: { isRunning: true } })
}))

const { MESSAGE_PARTS_COMPONENTS } = await import('../thread/message-parts')
const Row = MESSAGE_PARTS_COMPONENTS.tools.Fallback

const shown = (part: object) => {
  const { container } = render(<Row {...(part as ComponentProps<typeof Row>)} />)

  return container.textContent?.replace(/\s/g, '')
}

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  __resetElapsedTimerRegistryForTests()
})

// A reopened chat mounts the row long after the call began, with nothing remembered about it.
it.each([
  ['goes on counting from the start of the call', -95, '1:35'],
  ['counts from now when the stamp is ahead of this clock', 600, '0s']
])('a running row mounted mid-call %s', (_name, offset, time) => {
  vi.useFakeTimers({ now: 1_800_000_000_000 })

  const part = {
    args: { code: 'print(1)' },
    timestamp: 1_800_000_000 + offset,
    toolCallId: 'call-1',
    toolName: 'execute_code',
    type: 'tool-call'
  }

  expect(shown(part)).toContain(time)
})

// The call names no task, so the subagent card has no row for it until it answers.
it('a continued subagent the turn waits for has a running row with its timer', () => {
  vi.useFakeTimers({ now: 1_800_000_000_000 })

  const part = {
    args: { action: 'continue', message: 'check April too', subagent_id: 'sa-1' },
    timestamp: 1_800_000_000 - 95,
    toolCallId: 'call-2',
    toolName: 'delegate_task',
    type: 'tool-call'
  }

  expect(shown(part)).toContain('1:35')
})
