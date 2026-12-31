import type { ThreadMessage } from '@assistant-ui/react'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { $activeSessionId } from '@/store/session'
import { clearDismissedToolRows } from '@/store/tool-dismiss'
import { $toolDisclosureStates, setHideCodeDiffs, setToolViewMode } from '@/store/tool-view'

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
  return runningMessage(
    id,
    [toolCall('term-row', 'terminal', { command: 'echo hi' }, { exit_code: 0, stdout: 'hi' })],
    status
  )
}

const Harness = ({ message, sessionKey }: { message: ThreadMessage; sessionKey?: string }) => (
  <ThreadRuntime messages={[userMessage(), message]}>
    <Thread sessionKey={sessionKey} />
  </ThreadRuntime>
)

const DIFF = "--- a/publish.py\n+++ b/publish.py\n@@ -1 +1 @@\n-print('before')\n+print('after')"

function mixedMessage(messageId = 'assistant-file-edit'): ThreadMessage {
  return runningMessage(messageId, [
    toolCall('run-terminal', 'terminal', { command: 'ls' }, { exit_code: 0, stdout: 'publish.py' }),
    toolCall('edit-1', 'patch', { path: '/repo/publish.py' }, { success: true, inline_diff: DIFF })
  ])
}

// A finished turn folds its work into one "Worked for" line; this opens it.
const workToggle = (container: HTMLElement) =>
  container.querySelector<HTMLButtonElement>('[data-slot="aui_turn-work-summary"] button[aria-expanded]')

const rowToggle = (container: HTMLElement) =>
  container.querySelector<HTMLButtonElement>('[data-tool-row] button[aria-expanded]')

const activityToggle = (container: HTMLElement) =>
  container.querySelector<HTMLButtonElement>('[data-tool-row]:not([data-file-edit]) button[aria-expanded]')

const fileEditToggle = (container: HTMLElement) =>
  container.querySelector<HTMLButtonElement>('[data-tool-row][data-file-edit] button[aria-expanded]')

const rowDrawer = (container: HTMLElement) =>
  container.querySelector<HTMLElement>('[data-tool-row] [data-slot="tool-drawer-body"]')

beforeEach(() => {
  $activeSessionId.set('sess-drawer')
  $toolDisclosureStates.set({})
  setHideCodeDiffs(false)
  setToolViewMode('product')
  clearDismissedToolRows()
})

afterEach(() => {
  cleanup()
  $activeSessionId.set(null)
  clearDismissedToolRows()
  globalThis.document.documentElement.removeAttribute('data-renderer-animations-paused')
})

describe('auto-retract on the next step', () => {
  it("lists a live turn's calls as closed one-line rows, with no summary or ticker", async () => {
    const { container } = render(<Harness message={groupMessage()} />)

    await waitFor(() => expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(2))
    for (const toggle of container.querySelectorAll('[data-tool-row] button[aria-expanded]')) {
      expect(toggle.getAttribute('aria-expanded')).toBe('false')
    }
    expect(container.querySelector('[data-tool-summary]')).toBeNull()
    expect(container.querySelector('[data-tool-ticker]')).toBeNull()
  })

  it('folds a settled turn behind one closed line with no rows mounted', async () => {
    const { container } = render(<Harness message={groupMessage('assistant-drawer-settled', 'complete')} />)

    await waitFor(() => expect(workToggle(container)).not.toBeNull())
    expect(workToggle(container)?.getAttribute('aria-expanded')).toBe('false')
    expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(0)

    fireEvent.click(workToggle(container)!)
    await waitFor(() => expect(container.querySelectorAll('[data-tool-row]')).toHaveLength(2))
  })

  it('keeps a file-edit diff open when the agent moves on to its next step', async () => {
    const message = mixedMessage()
    const { container, rerender } = render(<Harness message={message} />)

    await waitFor(() => expect(fileEditToggle(container)).not.toBeNull())
    const editToggle = fileEditToggle(container)!
    expect(editToggle.getAttribute('aria-expanded')).toBe('true')

    // The diff records its own intent in the `tool-diff:` namespace.
    fireEvent.click(editToggle)
    await waitFor(() => expect(editToggle.getAttribute('aria-expanded')).toBe('false'))
    expect($toolDisclosureStates.get()['tool-diff:assistant-file-edit:tool:edit-1']).toBe(false)

    fireEvent.click(editToggle)
    await waitFor(() => expect(editToggle.getAttribute('aria-expanded')).toBe('true'))
    expect($toolDisclosureStates.get()['tool-diff:assistant-file-edit:tool:edit-1']).toBe(true)

    // Give the retract something real to close: an open activity row.
    fireEvent.click(activityToggle(container)!)
    await waitFor(() => expect(activityToggle(container)?.getAttribute('aria-expanded')).toBe('true'))

    rerender(
      <Harness
        message={runningMessage(message.id, [
          ...(message.content as unknown[]),
          { type: 'reasoning', text: 'Next thought.' }
        ])}
      />
    )

    await waitFor(() => expect(activityToggle(container)?.getAttribute('aria-expanded')).toBe('false'))
    expect(fileEditToggle(container)?.getAttribute('aria-expanded')).toBe('true')
    expect($toolDisclosureStates.get()['tool-diff:assistant-file-edit:tool:edit-1']).toBe(true)
  })

  it('retracts an open row when the reply starts streaming', async () => {
    const message = singleRowMessage()
    const { container, rerender } = render(<Harness message={message} />)

    await waitFor(() => expect(rowToggle(container)).not.toBeNull())
    fireEvent.click(rowToggle(container)!)
    await waitFor(() => expect(rowToggle(container)?.getAttribute('aria-expanded')).toBe('true'))

    rerender(
      <Harness
        message={runningMessage(message.id, [
          ...(message.content as unknown[]),
          { type: 'text', text: 'Here is the answer.' }
        ])}
      />
    )

    await waitFor(() => expect(rowToggle(container)?.getAttribute('aria-expanded')).toBe('false'))
  })

  it('retracts a row the user opened when the turn settles', async () => {
    const { container, rerender } = render(<Harness message={singleRowMessage()} />)

    await waitFor(() => expect(rowToggle(container)).not.toBeNull())
    fireEvent.click(rowToggle(container)!)
    await waitFor(() => expect(rowToggle(container)?.getAttribute('aria-expanded')).toBe('true'))
    expect(rowDrawer(container)).not.toBeNull()

    rerender(<Harness message={singleRowMessage('assistant-drawer-row', 'complete')} />)

    // The settled turn folds; opened again, the row it holds is closed.
    await waitFor(() => expect(workToggle(container)).not.toBeNull())
    fireEvent.click(workToggle(container)!)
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
    expect(globalThis.document.activeElement).toBe(body)

    rerender(
      <Harness
        message={runningMessage('assistant-drawer-row', [
          toolCall('term-row', 'terminal', { command: 'echo hi' }, { exit_code: 0, stdout: 'hi' }),
          { type: 'reasoning', text: 'Next thought.' }
        ])}
      />
    )

    await waitFor(() => expect(globalThis.document.activeElement).toBe(rowToggle(container)))
    expect(rowToggle(container)?.getAttribute('aria-expanded')).toBe('false')
    expect(rowDrawer(container)?.hasAttribute('inert')).toBe(true)
    expect(rowDrawer(container)?.getAttribute('aria-hidden')).toBe('true')
    expect(container.querySelector('[data-tool-row] [aria-live]')).toBeNull()
  })

  it('retracts without motion when renderer animations are paused', async () => {
    globalThis.document.documentElement.setAttribute('data-renderer-animations-paused', '')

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

    await waitFor(() => expect(workToggle(container)).not.toBeNull())
    fireEvent.click(workToggle(container)!)
    await waitFor(() => expect(rowToggle(container)).not.toBeNull())
    expect(rowToggle(container)?.getAttribute('aria-expanded')).toBe('false')
    expect($toolDisclosureStates.get()[id]).toBe(false)
  })
})

describe('image viewer opened from a drawer', () => {
  const IMAGE = 'https://example.com/shot.png'
  const vision = toolCall('vision-1', 'vision_analyze', { image_url: IMAGE }, { success: true, analysis: 'A chart.' })
  const analyzing = runningMessage('assistant-vision', [vision])
  const answering = runningMessage('assistant-vision', [vision, { type: 'text', text: 'The chart shows' }])

  async function openZoomedViewer(container: HTMLElement) {
    await waitFor(() => expect(rowToggle(container)).not.toBeNull())
    fireEvent.click(rowToggle(container)!)
    await waitFor(() => expect(rowDrawer(container)?.querySelector('img')).toBeTruthy())
    fireEvent.click(rowDrawer(container)!.querySelector('img')!)
    fireEvent.click(await screen.findByRole('button', { name: /zoom in/i }))
    expect(screen.getByText('125%')).toBeTruthy()

    return screen.getByRole('dialog')
  }

  it('keeps the viewer and its zoom when the next step retracts the drawer (#177595)', async () => {
    const { container, rerender } = render(<Harness message={analyzing} />)
    const dialog = await openZoomedViewer(container)

    rerender(<Harness message={answering} />)
    await waitFor(() => expect(rowDrawer(container)).toBeNull())

    expect(screen.getByRole('dialog')).toBe(dialog)
    expect(within(dialog).getByText('125%')).toBeTruthy()

    fireEvent.keyDown(dialog, { key: 'Escape' })
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  })

  it('opens one viewer when two chats show the same image, and closes it with the session', async () => {
    const first = render(<Harness message={analyzing} sessionKey="chat-1" />)
    render(<Harness message={analyzing} sessionKey="chat-2" />)
    await openZoomedViewer(first.container)

    expect(screen.getAllByRole('dialog', { hidden: true })).toHaveLength(1)

    // The user opens another chat in the first pane: its stored chat changes, not only the runtime id.
    first.rerender(<Harness message={analyzing} sessionKey="chat-3" />)
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  })
})
