import type { ThreadMessage } from '@assistant-ui/react'
import { cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { $activeSessionId } from '@/store/session'
import { clearDismissedToolRows } from '@/store/tool-dismiss'
import { $toolDisclosureStates } from '@/store/tool-view'

import { stubThreadEnvironment, stubThreadViewportSize, ThreadRuntime, userMessage } from '../test-utils'
import { Thread } from '../thread'

import { toolEntryDisclosureId } from './fallback-model/targets'

stubThreadEnvironment()
stubThreadViewportSize()

const createdAt = new Date('2026-12-01T00:00:00.000Z')

const metadata = {
  unstable_state: null,
  unstable_annotations: [],
  unstable_data: [],
  steps: [],
  custom: {}
}

function toolCall(toolCallId: string, toolName: string, args: Record<string, unknown>, result?: unknown) {
  return {
    type: 'tool-call' as const,
    toolCallId,
    toolName,
    args,
    argsText: JSON.stringify(args),
    result
  }
}

function runningMessage(id: string, content: unknown[], status: 'complete' | 'running' = 'running'): ThreadMessage {
  return {
    id,
    role: 'assistant',
    content,
    status: status === 'running' ? { type: 'running' } : { type: 'complete', reason: 'stop' },
    createdAt,
    metadata
  } as unknown as ThreadMessage
}

function groupMessage(id = 'assistant-drawer-group', status: 'complete' | 'running' = 'running'): ThreadMessage {
  return runningMessage(
    id,
    [
      toolCall('read-1', 'read_file', { path: '/repo/a.ts' }, { content: 'export const a = 1' }),
      toolCall('term-1', 'terminal', { command: 'ls -la' }, { exit_code: 0, stdout: 'a.ts' })
    ],
    status
  )
}

function singleRowMessage(id = 'assistant-drawer-row', status: 'complete' | 'running' = 'running'): ThreadMessage {
  return runningMessage(id, [toolCall('term-row', 'terminal', { command: 'echo hi' }, { exit_code: 0, stdout: 'hi' })], status)
}

const Harness = ({ message }: { message: ThreadMessage }) => (
  <ThreadRuntime messages={[userMessage(), message]}>
    <Thread />
  </ThreadRuntime>
)

const groupToggle = (container: HTMLElement) =>
  container.querySelector<HTMLButtonElement>('[data-tool-summary] button[aria-expanded]')

const rowToggle = (container: HTMLElement) =>
  container.querySelector<HTMLButtonElement>('[data-tool-row] button[aria-expanded]')

const rowDrawer = (container: HTMLElement) =>
  container.querySelector<HTMLElement>('[data-tool-row] [data-slot="tool-drawer-body"]')

beforeEach(() => {
  $activeSessionId.set('sess-drawer')
  $toolDisclosureStates.set({})
  clearDismissedToolRows()
})

afterEach(() => {
  cleanup()
  $activeSessionId.set(null)
  clearDismissedToolRows()
  document.documentElement.removeAttribute('data-renderer-animations-paused')
})

describe('auto-retract on the next step', () => {
  it('starts tool rows and groups closed', async () => {
    const { container } = render(<Harness message={groupMessage()} />)

    await waitFor(() => expect(groupToggle(container)).not.toBeNull())
    expect(groupToggle(container)?.getAttribute('aria-expanded')).toBe('false')
    // Live, the collapsed run is the one-line ticker, not the step list.
    expect(container.querySelector('[data-tool-ticker]')).not.toBeNull()
    expect(container.querySelector('[data-tool-steps]')).toBeNull()
  })

  it('starts a settled group closed with no rows mounted', async () => {
    const { container } = render(<Harness message={groupMessage('assistant-drawer-settled', 'complete')} />)

    await waitFor(() => expect(groupToggle(container)).not.toBeNull())
    expect(groupToggle(container)?.getAttribute('aria-expanded')).toBe('false')
    expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(0)
  })

  it('keeps a group open while another call joins the same run', async () => {
    const message = groupMessage()
    const { container, rerender } = render(<Harness message={message} />)

    await waitFor(() => expect(groupToggle(container)).not.toBeNull())
    fireEvent.click(groupToggle(container)!)
    await waitFor(() => expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(2))

    rerender(
      <Harness
        message={runningMessage(message.id, [
          ...(message.content as unknown[]),
          toolCall('term-2', 'terminal', { command: 'pwd' })
        ])}
      />
    )

    await waitFor(() => expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(3))
    expect(groupToggle(container)?.getAttribute('aria-expanded')).toBe('true')
  })

  it('retracts an open group when a reasoning block starts', async () => {
    const message = groupMessage()
    const { container, rerender } = render(<Harness message={message} />)

    await waitFor(() => expect(groupToggle(container)).not.toBeNull())
    fireEvent.click(groupToggle(container)!)
    await waitFor(() => expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(2))

    rerender(
      <Harness
        message={runningMessage(message.id, [
          ...(message.content as unknown[]),
          { type: 'reasoning', text: 'I have what I need.' }
        ])}
      />
    )

    await waitFor(() => expect(groupToggle(container)?.getAttribute('aria-expanded')).toBe('false'))
    await waitFor(() => expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(0), { timeout: 2000 })
  })

  it('retracts an open group when the reply starts streaming', async () => {
    const message = groupMessage()
    const { container, rerender } = render(<Harness message={message} />)

    await waitFor(() => expect(groupToggle(container)).not.toBeNull())
    fireEvent.click(groupToggle(container)!)
    await waitFor(() => expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(2))

    rerender(
      <Harness
        message={runningMessage(message.id, [
          ...(message.content as unknown[]),
          { type: 'text', text: 'Here is the answer.' }
        ])}
      />
    )

    await waitFor(() => expect(groupToggle(container)?.getAttribute('aria-expanded')).toBe('false'))
  })

  it('retracts a row the user opened when the turn settles', async () => {
    const { container, rerender } = render(<Harness message={singleRowMessage()} />)

    await waitFor(() => expect(rowToggle(container)).not.toBeNull())
    fireEvent.click(rowToggle(container)!)
    await waitFor(() => expect(rowToggle(container)?.getAttribute('aria-expanded')).toBe('true'))
    expect(rowDrawer(container)).not.toBeNull()

    rerender(<Harness message={singleRowMessage('assistant-drawer-row', 'complete')} />)

    await waitFor(() => expect(rowToggle(container)?.getAttribute('aria-expanded')).toBe('false'))
    await waitFor(() => expect(rowDrawer(container)).toBeNull(), { timeout: 2000 })
  })

  it('moves focus out, marks the retracting body inert, and does not announce it', async () => {
    const { container, rerender } = render(<Harness message={singleRowMessage()} />)

    await waitFor(() => expect(rowToggle(container)).not.toBeNull())
    fireEvent.click(rowToggle(container)!)
    await waitFor(() => expect(rowDrawer(container)).not.toBeNull())

    const body = rowDrawer(container)!
    body.setAttribute('tabindex', '-1')
    body.focus()
    expect(document.activeElement).toBe(body)

    rerender(
      <Harness
        message={runningMessage('assistant-drawer-row', [
          toolCall('term-row', 'terminal', { command: 'echo hi' }, { exit_code: 0, stdout: 'hi' }),
          { type: 'reasoning', text: 'Next thought.' }
        ])}
      />
    )

    await waitFor(() => expect(document.activeElement).toBe(rowToggle(container)))
    expect(rowToggle(container)?.getAttribute('aria-expanded')).toBe('false')
    expect(rowDrawer(container)?.hasAttribute('inert')).toBe(true)
    expect(rowDrawer(container)?.getAttribute('aria-hidden')).toBe('true')
    expect(container.querySelector('[data-tool-row] [aria-live]')).toBeNull()
  })

  it('retracts without motion when renderer animations are paused', async () => {
    document.documentElement.setAttribute('data-renderer-animations-paused', '')

    const { container, rerender } = render(<Harness message={singleRowMessage()} />)

    await waitFor(() => expect(rowToggle(container)).not.toBeNull())
    fireEvent.click(rowToggle(container)!)
    await waitFor(() => expect(rowDrawer(container)).not.toBeNull())
    expect(rowDrawer(container)?.style.transition).toBe('none')

    rerender(
      <Harness
        message={runningMessage('assistant-drawer-row', [
          toolCall('term-row', 'terminal', { command: 'echo hi' }, { exit_code: 0, stdout: 'hi' }),
          { type: 'reasoning', text: 'I have what I need.' }
        ])}
      />
    )

    await waitFor(() => expect(rowToggle(container)?.getAttribute('aria-expanded')).toBe('false'))
    // No closing frame: the retracted row is gone in the same commit.
    expect(rowDrawer(container)).toBeNull()
  })
})

describe('history restores collapsed', () => {
  it('drops a disclosure persisted open before the row mounted', async () => {
    const message = singleRowMessage('assistant-history-row', 'complete')
    const id = toolEntryDisclosureId(message.id, {
      toolCallId: 'term-row',
      toolName: 'terminal',
      args: { command: 'echo hi' }
    })

    $toolDisclosureStates.set({ [id]: true, 'tool-run:assistant-drawer-row:term-row': true })

    const { container } = render(<Harness message={message} />)

    await waitFor(() => expect(rowToggle(container)).not.toBeNull())
    expect(rowToggle(container)?.getAttribute('aria-expanded')).toBe('false')
    expect($toolDisclosureStates.get()[id]).toBe(false)
  })
})
