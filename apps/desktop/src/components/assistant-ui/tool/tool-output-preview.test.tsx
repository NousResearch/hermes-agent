// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import type { ComponentProps } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestLocalMode, setApiRequestProfile } from '@/api/client'
import { getLatestSessionMessages } from '@/api/sessions'
import { PRIMARY_SESSION_VIEW, type SessionView, SessionViewProvider } from '@/app/chat/session-view'
import { reconcileLocalAssistantTimeline, toChatMessages } from '@/lib/chat-messages'
import { $selectedStoredSessionId, setSessionOwnerHint } from '@/store/session'
import { $sessionTiles } from '@/store/session-states'
import { clearToolOutputExpansions } from '@/store/tool-output-expansion'
import { $toolDisclosureStates, setToolDisclosureOpen } from '@/store/tool-view'

import { ToolInspectionProvider } from './tool-inspection'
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
    $sessionTiles.set([])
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


  it('opens the inspector with the full stored result and retains copy semantics', async () => {
    const fullOutput = 'x'.repeat(25000) + ' INSPECTOR_TAIL'
    api.mockResolvedValueOnce({
      message: { content: JSON.stringify({ stdout: fullOutput }), id: 42, role: 'tool' },
      profile: 'work', session_id: 'stored-preview-sess'
    })
    const hydrated = toChatMessages([
      { content: '', id: 10, role: 'assistant', timestamp: 1000, tool_calls: [
        { function: { arguments: '{}', name: 'terminal' }, id: 'call-big', type: 'function' }
      ] },
      { content: JSON.stringify({ stdout: 'x'.repeat(2048) }), content_bytes: fullOutput.length,
        content_chars: fullOutput.length, content_truncated: true, id: 42, role: 'tool',
        timestamp: 1001, tool_call_id: 'call-big', tool_name: 'terminal' } as never
    ])
    const part = hydrated[0]?.parts.find(p => p.type === 'tool-call') as unknown as ComponentProps<typeof ToolFallback>
    render(<ToolInspectionProvider scope="stored-preview-sess"><ToolFallback {...part} /></ToolInspectionProvider>)
    fireEvent.click(await screen.findByRole('button', { name: 'Open tool details' }))
    const stdout = await screen.findByRole('button', { name: 'stdout' })
    fireEvent.click(stdout)
    await waitFor(() => expect(screen.getByRole('region', { name: 'stdout' })).toBeTruthy())
    fireEvent.change(screen.getByRole('textbox', { name: 'Find in section (case-sensitive)' }), { target: { value: 'INSPECTOR_TAIL' } })
    expect(screen.getByRole('region', { name: 'stdout' }).textContent).toContain('INSPECTOR_TAIL')
    fireEvent.click(screen.getByRole('button', { name: 'Copy section' }))
    await waitFor(() => expect(writeClipboardText).toHaveBeenCalledWith(fullOutput))
    expect(api).toHaveBeenCalledWith(expect.objectContaining({path: '/api/sessions/stored-preview-sess/messages/42?profile=work'}))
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

  it('expands a tile row from the owner its transcript was read from, not the foreground profile', async () => {
    // Two profiles can hold the same stored id and row id (a cloned home). The tile
    // reads its transcript through its own owner route, so Show all must too.
    const hydrated = toChatMessages([
      {
        content: '',
        id: 30,
        role: 'assistant',
        timestamp: 3000,
        tool_calls: [
          {
            function: { arguments: JSON.stringify({ command: 'make' }), name: 'terminal' },
            id: 'call-tile',
            type: 'function'
          }
        ]
      },
      {
        content: JSON.stringify({ exit_code: 0, output: 'T'.repeat(2048) }),
        content_bytes: 9000,
        content_chars: 9000,
        content_truncated: true,
        id: 42,
        role: 'tool',
        timestamp: 3001,
        tool_call_id: 'call-tile',
        tool_name: 'terminal'
      } as never
    ])

    setSessionOwnerHint('stored-preview-sess', { connectionId: 'local', mode: 'local', profile: 'work' })
    $sessionTiles.set([
      {
        ownerRoute: { connectionId: 'local', mode: 'local', profile: 'bot' },
        runtimeId: 'rt-tile',
        storedSessionId: 'stored-preview-sess'
      }
    ])

    const tileView: SessionView = {
      ...PRIMARY_SESSION_VIEW,
      $runtimeId: atom<string | null>('rt-tile'),
      $storedId: atom<string | null>('stored-preview-sess'),
      $transcriptStoredId: atom<string | null>('stored-preview-sess'),
      kind: 'tile'
    }

    const props = hydrated[0]!.parts[0] as unknown as ComponentProps<typeof ToolFallback>
    setToolDisclosureOpen(toolEntryDisclosureId('msg-preview', props), true)
    api.mockResolvedValueOnce({
      message: {
        content: JSON.stringify({ exit_code: 0, output: `${'T'.repeat(4096)}\nBOT_FULL` }),
        id: 42,
        role: 'tool'
      },
      profile: 'bot',
      session_id: 'stored-preview-sess'
    })
    render(
      <SessionViewProvider value={tileView}>
        <ToolFallback {...props} />
      </SessionViewProvider>
    )

    fireEvent.click(await screen.findByRole('button', { name: /show all/i }))

    await waitFor(() =>
      expect(api).toHaveBeenCalledWith(
        expect.objectContaining({ path: '/api/sessions/stored-preview-sess/messages/42?profile=bot' })
      )
    )
    expect(await screen.findByText(/BOT_FULL/)).toBeTruthy()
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

  // HADESK-575: a cron schedule list is bounded (20 rows) but a 5rem inner
  // scroller still hid most of it. The card's drawer is the disclosure; the
  // detail itself now flows.
  it('renders a cron job schedule detail at its natural height', () => {
    const jobs = Array.from({ length: 8 }, (_, index) => ({
      id: `job-${index}`,
      name: `Job ${index + 1}`,
      schedule_display: 'Every 5 minutes'
    }))
    const hydrated = toChatMessages([
      {
        content: '',
        id: 50,
        role: 'assistant',
        timestamp: 5000,
        tool_calls: [
          {
            function: { arguments: JSON.stringify({ action: 'list' }), name: 'cronjob' },
            id: 'call-cron',
            type: 'function'
          }
        ]
      },
      {
        content: JSON.stringify({ jobs }),
        id: 51,
        role: 'tool',
        timestamp: 5001,
        tool_call_id: 'call-cron',
        tool_name: 'cronjob'
      } as never
    ])

    const props = hydrated[0]!.parts[0] as unknown as ComponentProps<typeof ToolFallback>
    setToolDisclosureOpen(toolEntryDisclosureId('msg-preview', props), true)

    const { container } = render(<ToolFallback {...props} />)

    const detail = container.querySelector('[data-slot="tool-detail"]')
    expect(detail?.textContent).toContain('Job 8')

    const body = detail?.firstElementChild
    expect(body).toBeTruthy()
    expect(body!.className).toContain('max-h-none')
    expect(body!.className).not.toContain('max-h-20')
  })
})
