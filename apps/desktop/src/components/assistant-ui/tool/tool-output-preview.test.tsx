// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { ComponentProps } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestLocalMode, setApiRequestProfile } from '@/api/client'
import { getLatestSessionMessages } from '@/api/sessions'
import { reconcileLocalAssistantTimeline, toChatMessages } from '@/lib/chat-messages'
import { $selectedStoredSessionId } from '@/store/session'
import { clearToolOutputExpansions } from '@/store/tool-output-expansion'
import { $toolDisclosureStates, setToolDisclosureOpen } from '@/store/tool-view'

import { toolEntryDisclosureId } from './fallback-model/targets'

const writeClipboardText = vi.fn(async (_text: string) => undefined)

vi.mock('@/lib/clipboard', () => ({
  writeClipboardText: (text: string) => writeClipboardText(text)
}))

vi.mock('@assistant-ui/react', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  useAuiState: (select: (state: unknown) => unknown) =>
    select({ message: { id: 'msg-preview', status: { type: 'complete' } }, thread: { isRunning: false } })
}))

const { ToolFallback } = await import('./fallback')

describe('tool output previews and on-demand Show all (HADESK-352)', () => {
  const api = vi.fn()

  beforeEach(() => {
    api.mockReset()
    writeClipboardText.mockClear()
    clearToolOutputExpansions()
    $toolDisclosureStates.set({})
    $selectedStoredSessionId.set('stored-preview-sess')
    setApiRequestLocalMode(true)
    setApiRequestProfile('work')
    setApiRequestConnection(null)
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api } })
  })

  afterEach(() => {
    cleanup()
    clearToolOutputExpansions()
    $toolDisclosureStates.set({})
    $selectedStoredSessionId.set(null)
    setApiRequestLocalMode(false)
    setApiRequestProfile(null)
    setApiRequestConnection(null)
    Reflect.deleteProperty(window, 'hermesDesktop')
  })

  it('requests opt-in 2 KB tool previews on getLatestSessionMessages', async () => {
    api.mockResolvedValueOnce({
      messages: [],
      pagination: { limit: 120, offset: 0, order: 'latest', returned: 0 },
      profile: 'work',
      session_id: 'stored-preview-sess'
    })

    await getLatestSessionMessages('stored-preview-sess', 'work')

    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({
        path: expect.stringContaining('tool_preview_chars=2048')
      })
    )
  })

  it('hydrates truncated preview metadata and expands full output on Show all', async () => {
    const previewOutput = 'A'.repeat(2048)
    const fullOutput = `${previewOutput}\n${'B'.repeat(22_000)}\nFINAL_TAIL_MARKER`
    const fullBytes = fullOutput.length + 30

    const hydrated = toChatMessages([
      {
        content: '',
        id: 10,
        role: 'assistant',
        timestamp: 1000,
        tool_calls: [
          {
            function: { arguments: JSON.stringify({ command: 'pytest -q' }), name: 'terminal' },
            id: 'call-big',
            type: 'function'
          }
        ]
      },
      {
        content: JSON.stringify({ exit_code: 0, output: previewOutput }),
        content_bytes: fullBytes,
        content_chars: fullBytes,
        content_truncated: true,
        id: 42,
        role: 'tool',
        timestamp: 1001,
        tool_call_id: 'call-big',
        tool_name: 'terminal'
      } as never
    ])

    const part = hydrated[0]?.parts.find(p => p.type === 'tool-call')
    expect(part).toBeDefined()

    api.mockResolvedValueOnce({
      message: {
        content: JSON.stringify({ exit_code: 0, output: fullOutput }),
        id: 42,
        role: 'tool',
        timestamp: 1001,
        tool_call_id: 'call-big',
        tool_name: 'terminal'
      },
      profile: 'work',
      session_id: 'stored-preview-sess'
    })

    const props = part as unknown as ComponentProps<typeof ToolFallback>
    setToolDisclosureOpen(toolEntryDisclosureId('msg-preview', props), true)
    render(<ToolFallback {...props} />)

    const showAllButton = await screen.findByRole('button', { name: /show all/i })
    expect(showAllButton).toBeTruthy()
    expect(screen.queryByText(/FINAL_TAIL_MARKER/)).toBeNull()

    fireEvent.click(showAllButton)

    await waitFor(() => {
      expect(screen.getByText(/FINAL_TAIL_MARKER/)).toBeTruthy()
    })
    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({
        path: '/api/sessions/stored-preview-sess/messages/42?profile=work'
      })
    )
    expect(screen.queryByRole('button', { name: /show all/i })).toBeNull()

    // Copy after expansion copies the full output.
    const copyBtn = screen.getByRole('button', { name: /copy output/i })
    fireEvent.click(copyBtn)
    await waitFor(() => {
      expect(writeClipboardText).toHaveBeenCalledWith(fullOutput)
    })
  })

  it('fetches and copies the full output when Copy is clicked before Show all', async () => {
    const previewOutput = 'P'.repeat(2048)
    const fullOutput = `${previewOutput}\nCOPIED_FULL_TAIL`

    const hydrated = toChatMessages([
      {
        content: '',
        id: 20,
        role: 'assistant',
        timestamp: 2000,
        tool_calls: [
          {
            function: { arguments: JSON.stringify({ command: 'cat big.log' }), name: 'terminal' },
            id: 'call-copy',
            type: 'function'
          }
        ]
      },
      {
        content: JSON.stringify({ exit_code: 0, output: previewOutput }),
        content_bytes: 9000,
        content_chars: 9000,
        content_truncated: true,
        id: 99,
        role: 'tool',
        timestamp: 2001,
        tool_call_id: 'call-copy',
        tool_name: 'terminal'
      } as never
    ])

    const props = hydrated[0]!.parts[0] as unknown as ComponentProps<typeof ToolFallback>
    setToolDisclosureOpen(toolEntryDisclosureId('msg-preview', props), true)

    api.mockResolvedValueOnce({
      message: {
        content: JSON.stringify({ exit_code: 0, output: fullOutput }),
        id: 99,
        role: 'tool',
        timestamp: 2001,
        tool_call_id: 'call-copy',
        tool_name: 'terminal'
      },
      profile: 'work',
      session_id: 'stored-preview-sess'
    })

    render(<ToolFallback {...props} />)

    fireEvent.click(screen.getByRole('button', { name: /copy output/i }))

    await waitFor(() => {
      expect(writeClipboardText).toHaveBeenCalledWith(fullOutput)
    })
  })

  it('reports Copy failed instead of copying the clipped preview when the full output cannot be fetched', async () => {
    const hydrated = toChatMessages([
      {
        content: '',
        id: 22,
        role: 'assistant',
        timestamp: 2200,
        tool_calls: [
          {
            function: { arguments: JSON.stringify({ command: 'cat big.log' }), name: 'terminal' },
            id: 'call-copy-offline',
            type: 'function'
          }
        ]
      },
      {
        content: JSON.stringify({ exit_code: 0, output: 'C'.repeat(2048) }),
        content_bytes: 9000,
        content_chars: 9000,
        content_truncated: true,
        id: 101,
        role: 'tool',
        timestamp: 2201,
        tool_call_id: 'call-copy-offline',
        tool_name: 'terminal'
      } as never
    ])

    const props = hydrated[0]!.parts[0] as unknown as ComponentProps<typeof ToolFallback>
    setToolDisclosureOpen(toolEntryDisclosureId('msg-preview', props), true)
    api.mockRejectedValueOnce(new Error('gateway unreachable'))
    render(<ToolFallback {...props} />)

    fireEvent.click(screen.getByRole('button', { name: /copy output/i }))

    expect(await screen.findByRole('button', { name: /copy failed/i })).toBeTruthy()
    expect(api).toHaveBeenCalledTimes(1)
    expect(writeClipboardText).not.toHaveBeenCalled()
  })

  it('shows an error and Try again when fetching the full output fails, then recovers on retry', async () => {
    const previewOutput = 'E'.repeat(2048)
    const fullOutput = `${previewOutput}\nRECOVERED_TAIL`

    const hydrated = toChatMessages([
      {
        content: '',
        id: 25,
        role: 'assistant',
        timestamp: 2500,
        tool_calls: [
          {
            function: { arguments: JSON.stringify({ command: 'cat err.log' }), name: 'terminal' },
            id: 'call-retry',
            type: 'function'
          }
        ]
      },
      {
        content: JSON.stringify({ exit_code: 0, output: previewOutput }),
        content_bytes: 8000,
        content_chars: 8000,
        content_truncated: true,
        id: 105,
        role: 'tool',
        timestamp: 2501,
        tool_call_id: 'call-retry',
        tool_name: 'terminal'
      } as never
    ])

    const props = hydrated[0]!.parts[0] as unknown as ComponentProps<typeof ToolFallback>
    setToolDisclosureOpen(toolEntryDisclosureId('msg-preview', props), true)

    api.mockRejectedValueOnce(new Error('gateway unreachable')).mockResolvedValueOnce({
      message: {
        content: JSON.stringify({ exit_code: 0, output: fullOutput }),
        id: 105,
        role: 'tool',
        timestamp: 2501,
        tool_call_id: 'call-retry',
        tool_name: 'terminal'
      },
      profile: 'work',
      session_id: 'stored-preview-sess'
    })

    render(<ToolFallback {...props} />)

    fireEvent.click(screen.getByRole('button', { name: /show all/i }))

    const retryBtn = await screen.findByRole('button', { name: /try again/i })
    expect(screen.getByText(/could not load full output/i)).toBeTruthy()

    fireEvent.click(retryBtn)

    await waitFor(() => {
      expect(screen.getByText(/RECOVERED_TAIL/)).toBeTruthy()
    })
  })

  it('degrades gracefully when an older gateway returns full output without truncation markers', () => {
    const fullOutput = 'line 1\nOLD_GATEWAY_FULL_BODY'
    const hydrated = toChatMessages([
      {
        content: '',
        id: 30,
        role: 'assistant',
        timestamp: 3000,
        tool_calls: [
          {
            function: { arguments: JSON.stringify({ command: 'echo ok' }), name: 'terminal' },
            id: 'call-old',
            type: 'function'
          }
        ]
      },
      {
        content: JSON.stringify({ exit_code: 0, output: fullOutput }),
        id: 31,
        role: 'tool',
        timestamp: 3001,
        tool_call_id: 'call-old',
        tool_name: 'terminal'
      }
    ])

    const props = hydrated[0]!.parts[0] as unknown as ComponentProps<typeof ToolFallback>
    setToolDisclosureOpen(toolEntryDisclosureId('msg-preview', props), true)
    render(<ToolFallback {...props} />)

    expect(screen.getByText(/OLD_GATEWAY_FULL_BODY/)).toBeTruthy()
    expect(screen.queryByRole('button', { name: /show all/i })).toBeNull()
  })

  it('preserves a locally held full tool result when a background refresh returns a truncated preview', () => {
    const localFull = toChatMessages([
      {
        content: '',
        id: 40,
        role: 'assistant',
        timestamp: 4000,
        tool_calls: [
          {
            function: { arguments: JSON.stringify({ command: 'ls' }), name: 'terminal' },
            id: 'call-live',
            type: 'function'
          }
        ]
      },
      {
        content: JSON.stringify({ exit_code: 0, output: 'LIVE_FULL_OUTPUT_END' }),
        id: 41,
        role: 'tool',
        timestamp: 4001,
        tool_call_id: 'call-live',
        tool_name: 'terminal'
      }
    ])

    const refreshedPreview = toChatMessages([
      {
        content: '',
        id: 40,
        role: 'assistant',
        timestamp: 4000,
        tool_calls: [
          {
            function: { arguments: JSON.stringify({ command: 'ls' }), name: 'terminal' },
            id: 'call-live',
            type: 'function'
          }
        ]
      },
      {
        content: JSON.stringify({ exit_code: 0, output: 'LIVE_PREVIEW' }),
        content_bytes: 5000,
        content_chars: 5000,
        content_truncated: true,
        id: 41,
        role: 'tool',
        timestamp: 4001,
        tool_call_id: 'call-live',
        tool_name: 'terminal'
      } as never
    ])

    const merged = reconcileLocalAssistantTimeline(refreshedPreview, localFull)
    const part = merged[0]!.parts[0] as { result?: { output?: string }; resultTruncated?: boolean }
    expect(part.result?.output).toBe('LIVE_FULL_OUTPUT_END')
    expect(part.resultTruncated).toBeUndefined()
  })
})
