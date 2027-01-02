import { useAssistantRuntime, useAuiState } from '@assistant-ui/react'
import { act, render } from '@testing-library/react'
import { atom } from 'nanostores'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { stubThreadEnvironment } from '@/components/assistant-ui/test-utils'
import { type TranscriptWindowValue, useTranscriptWindow } from '@/components/assistant-ui/thread/transcript-window'
import type { ChatMessage } from '@/lib/chat-messages'
import { coalesceToolOnlyAssistants, createToolMergeCache } from '@/lib/chat-runtime'
import { $transcriptTailBySessionId } from '@/store/transcript-tail'
import type { SessionMessage } from '@/types/hermes'

import { PRIMARY_SESSION_VIEW, SessionViewProvider } from './session-view'

import { ChatRuntimeBoundary } from '.'

stubThreadEnvironment()

const message = (rowId: number): ChatMessage => ({
  id: `live-${rowId}`,
  rowId,
  role: 'user',
  parts: [{ type: 'text', text: `prompt ${rowId}` }]
})

const page = (rowId: number) => ({
  session_id: 'stored',
  pagination: { has_older: true, has_newer: true, limit: 120, offset: 40, returned: 120, order: 'oldest' },
  messages: Array.from({ length: 120 }, (_, index) => ({
    id: rowId + index,
    role: 'user' as const,
    content: `prompt ${rowId + index}`,
    timestamp: rowId + index
  }))
})

beforeEach(() => {
  $transcriptTailBySessionId.set({})
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api: vi.fn() } })
})

function mount(storedId = 'stored') {
  const $messages = atom(Array.from({ length: 120 }, (_, index) => message(10_000 + index)))

  const view = {
    ...PRIMARY_SESSION_VIEW,
    $messages,
    $runtimeId: atom<string | null>('runtime'),
    $storedId: atom<string | null>(storedId)
  }

  let window!: Required<TranscriptWindowValue>
  let runtime!: NonNullable<ReturnType<typeof useAssistantRuntime>>

  function Observe() {
    window = useTranscriptWindow()
    runtime = useAssistantRuntime()!

    return null
  }

  const mutations = { onEdit: vi.fn(), onReload: vi.fn(), onCancel: vi.fn(), onThreadMessagesChange: vi.fn() }

  const rendered = render(
    <SessionViewProvider value={view}>
      <ChatRuntimeBoundary busy={false} suppressMessages={false} {...mutations}>
        <Observe />
      </ChatRuntimeBoundary>
    </SessionViewProvider>
  )

  return {
    view,
    mutations,
    ...rendered,
    get window() {
      return window
    },
    get runtime() {
      return runtime
    }
  }
}

describe('bounded direct history runtime', () => {
  it('keeps navigation consumers stable while a live assistant reply advances', () => {
    const mounted = mount()

    const live: ChatMessage = {
      id: 'streaming',
      role: 'assistant',
      pending: true,
      parts: [{ type: 'text', text: 'Working' }]
    }

    const prefix = mounted.view.$messages.get()

    act(() => mounted.view.$messages.set([...prefix, live]))
    const navigation = mounted.window

    act(() =>
      mounted.view.$messages.set([...prefix, { ...live, parts: [{ type: 'text', text: 'Working on the next step' }] }])
    )

    expect(mounted.window).toBe(navigation)
    expect(mounted.runtime.thread.getState().messages.at(-1)?.content[0]).toMatchObject({
      type: 'text',
      text: 'Working on the next step'
    })
  })

  it('reads one around page and selects it without replacing the live store', async () => {
    const api = vi.spyOn(window.hermesDesktop, 'api').mockResolvedValue(page(40))
    const mounted = mount()
    const live = mounted.view.$messages.get()
    let id: string | null = null
    await act(async () => {
      id = await mounted.window.revealRow(40, new AbortController().signal)
    })

    expect(api).toHaveBeenCalledTimes(1)
    const url = new URL(api.mock.calls[0][0].path, 'http://test')
    expect(url.pathname).toBe('/api/sessions/stored/messages/around')
    expect(url.searchParams.get('row_id')).toBe('40')
    expect(url.searchParams.get('limit')).toBe('120')
    expect(mounted.view.$messages.get()).toBe(live)
    expect(mounted.runtime.thread.getState().messages).toHaveLength(120)
    expect(mounted.runtime.thread.getState().messages.some(message => message.id === id)).toBe(true)
    expect(mounted.window.currentMessages?.find(message => message.rowId === 40)?.id).toBe(id)
    expect(mounted.window.isHistorical).toBe(true)
    expect(mounted.window.newerAvailable).toBe(true)
    act(() => {
      mounted.window.returnToLatest()
    })
    expect(mounted.window.isHistorical).toBe(false)
  })

  it('keeps history static during streaming and restores the newest live tail and capabilities', async () => {
    vi.spyOn(window.hermesDesktop, 'api').mockResolvedValue(page(40))
    const mounted = mount()
    await act(async () => {
      await mounted.window.revealRow(40, new AbortController().signal)
    })
    const historical = mounted.runtime.thread.getState().messages
    const snapshot = mounted.window
    // `edit` is the one capability that survives on a bounded page: the rail
    // jump is its only entry and it has no in-thread exit, so dropping it
    // wedged the inline composer after every far jump (#117298).
    expect(mounted.runtime.thread.getState().capabilities.edit).toBe(true)
    expect(mounted.runtime.thread.getState().capabilities.reload).toBe(false)
    expect(mounted.runtime.thread.getState().capabilities.switchToBranch).toBe(false)
    expect(mounted.runtime.thread.getState().isDisabled).toBe(true)
    act(() => {
      mounted.view.$messages.set([...mounted.view.$messages.get(), message(20_000)])
    })
    expect(mounted.runtime.thread.getState().messages).toBe(historical)
    expect(mounted.window).toBe(snapshot)
    expect(await mounted.window.expandWindow()).toBe(false)
    act(() => {
      mounted.window.returnToLatest()
    })
    expect(mounted.runtime.thread.getState().messages.at(-1)?.id).toBe('live-20000')
    expect(mounted.runtime.thread.getState().capabilities.edit).toBe(true)
    expect(mounted.runtime.thread.getState().capabilities.reload).toBe(true)
    expect(mounted.runtime.thread.getState().isDisabled).toBe(false)
    expect(mounted.window.isHistorical).toBe(false)

    for (const callback of Object.values(mounted.mutations)) {
      expect(callback).not.toHaveBeenCalled()
    }
  })

  it('reopens a refused edit with the typed text, but never over a newer edit', async () => {
    const mounted = mount()
    const { thread } = mounted.runtime
    const refusals: ((outcome: false) => void)[] = []
    mounted.mutations.onEdit.mockImplementation(() => new Promise(resolve => refusals.push(resolve)))

    const prompt: ChatMessage = {
      id: 'user-live',
      role: 'user',
      submissionId: 'live',
      parts: [{ type: 'text', text: 'original' }]
    }

    act(() => {
      mounted.view.$messages.set([prompt])
      thread.composer.setText('main draft')
    })
    const editor = thread.getMessageById(prompt.id).composer

    const send = (text: string) =>
      act(async () => {
        if (!editor.getState().isEditing) {
          editor.beginEdit()
        }

        editor.setText(text)
        editor.send()
      })

    await send('correction')
    expect(editor.getState().isEditing).toBe(false)
    await act(async () => refusals[0](false))
    expect(editor.getState()).toMatchObject({ isEditing: true, text: 'correction' })

    // The reply ends: the prompt's stored copy takes over under another id, and the text moves with it.
    act(() => mounted.view.$messages.set([{ ...prompt, id: 'stored-row', rowId: 15 }]))
    expect(thread.getMessageById('stored-row').composer.getState()).toMatchObject({ isEditing: true, text: 'correction' })
    act(() => {
      thread.getMessageById('stored-row').composer.cancel()
      mounted.view.$messages.set([prompt])
    })

    await send('correction')
    act(() => {
      editor.beginEdit()
      editor.setText('newer')
    })
    await act(async () => refusals[1](false))
    expect(editor.getState().text).toBe('newer')
    expect(thread.composer.getState().text).toBe('main draft')
    act(() => editor.cancel())

    // The reply ends while the edit is still being checked: the refused text reopens on the stored copy.
    await send('late correction')
    act(() => mounted.view.$messages.set([{ ...prompt, id: 'stored-row', rowId: 15 }]))
    await act(async () => refusals[2](false))
    expect(thread.getMessageById('stored-row').composer.getState()).toMatchObject({
      isEditing: true,
      text: 'late correction'
    })
  })

  it('keeps the edit composer available after a rail jump selects a history page', async () => {
    vi.spyOn(window.hermesDesktop, 'api').mockResolvedValue(page(40))
    const mounted = mount()
    await act(async () => {
      await mounted.window.revealRow(40, new AbortController().signal)
    })

    expect(mounted.window.isHistorical).toBe(true)
    expect(mounted.runtime.thread.getState().capabilities.edit).toBe(true)

    // The exact gesture that was dead: clicking a message on the bounded page
    // the rail selected. With `onEdit` dropped on a history page this threw
    // "Runtime does not support editing" (ExternalStoreThreadRuntimeCore
    // .beginEdit) and left the composer unopenable for every message, healed
    // only by the floating jump button's returnToLatest.
    const composer = mounted.runtime.thread.getMessageByIndex(0).composer

    expect(() =>
      act(() => {
        composer.beginEdit()
      })
    ).not.toThrow()
    expect(composer.getState().isEditing).toBe(true)

    act(() => {
      composer.cancel()
    })
    act(() => {
      mounted.window.returnToLatest()
    })
    expect(composer.getState().isEditing).toBe(false)
  })

  it('latest request wins even when the bridge ignores cancellation', async () => {
    const resolves: ((value: ReturnType<typeof page>) => void)[] = []
    vi.spyOn(window.hermesDesktop, 'api').mockImplementation(() => new Promise(resolve => resolves.push(resolve)))
    const mounted = mount()
    let first!: Promise<string | null>
    let second!: Promise<string | null>
    act(() => {
      first = mounted.window.revealRow(40, new AbortController().signal)
      second = mounted.window.revealRow(400, new AbortController().signal)
    })
    expect(await first).toBeNull()
    await act(async () => {
      resolves[1](page(400))
      await second
    })
    const selected = mounted.window.currentMessages
    await act(async () => {
      resolves[0](page(40))
      await Promise.resolve()
    })
    expect(mounted.window.currentMessages).toBe(selected)
    expect(selected[0].rowId).toBe(400)
  })

  it.each(['abort', 'latest', 'session', 'unmount'] as const)('discards pending reads on %s', async action => {
    let resolve!: (value: ReturnType<typeof page>) => void
    vi.spyOn(window.hermesDesktop, 'api').mockImplementation(
      () =>
        new Promise(done => {
          resolve = done
        })
    )
    const mounted = mount()
    const signal = new AbortController()
    let pending!: Promise<string | null>
    act(() => {
      pending = mounted.window.revealRow(40, signal.signal)
    })
    act(() => {
      if (action === 'abort') {
        signal.abort()
      }

      if (action === 'latest') {
        mounted.window.returnToLatest()
      }

      if (action === 'session') {
        mounted.view.$storedId.set('next-session')
        mounted.view.$runtimeId.set('next-runtime')
        mounted.view.$messages.set([message(30_000)])
      }

      if (action === 'unmount') {
        mounted.unmount()
      }
    })
    expect(await pending).toBeNull()
    await act(async () => {
      resolve(page(40))
      await Promise.resolve()
    })
    expect(mounted.view.$messages.get().some(message => message.rowId === 40)).toBe(false)
    expect(mounted.window.isHistorical).toBe(false)
  })

  it('rejects oversized, missing-target and failed responses without losing the selected page', async () => {
    const api = vi.spyOn(window.hermesDesktop, 'api').mockResolvedValue(page(40))
    const mounted = mount()
    await act(async () => {
      await mounted.window.revealRow(40, new AbortController().signal)
    })
    const selected = mounted.window.currentMessages

    for (const response of [
      { ...page(400), messages: [...page(400).messages, ...page(600).messages] },
      page(800),
      null
    ]) {
      if (response) {
        api.mockResolvedValueOnce(response)
      } else {
        api.mockRejectedValueOnce(new Error('offline'))
      }

      await act(async () => {
        expect(await mounted.window.revealRow(400, new AbortController().signal)).toBeNull()
      })
      expect(mounted.window.currentMessages).toBe(selected)
    }
  })
})

/** A complete metadata page: prompt marks are all the range a reader can walk. */
const index = (rowIds: number[]) => ({
  entries: rowIds.map(rowId => ({ row_id: rowId, preview: `prompt ${rowId}` })),
  pagination: { next_cursor: null, has_more: false }
})

describe('paging earlier from an open history window', () => {
  it('keeps earlier messages reachable after a jump to an older mark', async () => {
    const api = vi
      .spyOn(window.hermesDesktop, 'api')
      .mockResolvedValueOnce(page(4000))
      .mockResolvedValueOnce(index([3880, 4000]))
      .mockResolvedValueOnce({ ...page(3880), pagination: { ...page(3880).pagination, has_older: false } })

    const mounted = mount()
    const live = mounted.view.$messages.get()

    await act(async () => {
      await mounted.window.revealRow(4000, new AbortController().signal)
    })
    // The row was reached from the rail, but everything before it is still
    // back there: the transcript's own entry point must not retire.
    expect(mounted.window.olderAvailable).toBe(true)

    let grew = false
    await act(async () => {
      grew = (await mounted.window.expandWindow()) === true
    })
    expect(grew).toBe(true)

    const rows = mounted.window.currentMessages?.map(message => message.rowId) ?? []

    expect(rows[0]).toBe(3880)
    expect(rows).toHaveLength(240)
    expect(new Set(rows).size).toBe(240)
    // The prepended page started at the session's first prompt: now retire.
    expect(mounted.window.olderAvailable).toBe(false)
    expect(await mounted.window.expandWindow()).toBe(false)
    expect(mounted.view.$messages.get()).toBe(live)
    expect(api.mock.calls.map(call => call[0].path)).toEqual([
      expect.stringContaining('around?row_id=4000'),
      expect.stringContaining('/timeline?limit=500'),
      expect.stringContaining('around?row_id=3880')
    ])
  })

  it('shows the older page on its own when a turn longer than the page limit separates it from the anchor', async () => {
    vi.spyOn(window.hermesDesktop, 'api')
      // 300 display rows precede the anchor; the previous prompt's forward
      // page (offset 40, 120 rows) ends 140 rows short of it.
      .mockResolvedValueOnce({ ...page(4000), pagination: { ...page(4000).pagination, offset: 300 } })
      .mockResolvedValueOnce(index([3700, 4000]))
      .mockResolvedValueOnce(page(3700))
    const mounted = mount('stored-gap')

    await act(async () => {
      await mounted.window.revealRow(4000, new AbortController().signal)
    })
    const beforePrepend = vi.fn()
    let grew = false
    await act(async () => {
      grew = (await mounted.window.expandWindow(beforePrepend)) === true
    })

    expect(grew).toBe(true)
    const rows = mounted.window.currentMessages?.map(message => message.rowId) ?? []
    // Never one continuous transcript with a silent hole before 4000.
    expect(rows).toEqual(Array.from({ length: 120 }, (_, index) => 3700 + index))
    expect(beforePrepend).not.toHaveBeenCalled()
  })

  it('retires the entry point when the complete index lists no prompt before the window', async () => {
    const api = vi
      .spyOn(window.hermesDesktop, 'api')
      // The backend counts rows before this page, but none of them is a prompt mark.
      .mockResolvedValueOnce(page(4000))
      .mockResolvedValueOnce(index([4000]))

    const mounted = mount('stored-unlisted')

    await act(async () => {
      await mounted.window.revealRow(4000, new AbortController().signal)
    })
    expect(mounted.window.olderAvailable).toBe(true)

    let grew = true
    await act(async () => {
      grew = (await mounted.window.expandWindow()) === true
    })
    expect(grew).toBe(false)
    // No page can ever arrive: stop offering one instead of failing forever.
    expect(mounted.window.olderAvailable).toBe(false)
    expect(mounted.window.currentMessages?.[0]?.rowId).toBe(4000)
    expect(await mounted.window.expandWindow()).toBe(false)
    expect(api).toHaveBeenCalledTimes(2)
  })

  it('treats tool-heavy pages as contiguous using wire-row offsets rather than folded message counts', async () => {
    const toolHeavyPage = (startRow: number, offset: number) => ({
      session_id: 'stored-tools',
      pagination: { has_older: true, has_newer: true, limit: 120, offset, returned: 120, order: 'oldest' },
      messages: [
        { id: startRow, role: 'user' as const, content: `prompt ${startRow}`, timestamp: startRow },
        ...Array.from({ length: 119 }, (_, idx) => ({
          id: startRow + 1 + idx,
          role: 'assistant' as const,
          content: idx === 118 ? `reply ${startRow}` : '',
          timestamp: startRow + 1 + idx
        }))
      ]
    })

    vi.spyOn(window.hermesDesktop, 'api')
      // Page at offset 200 (120 raw rows that fold into 2 ChatMessages).
      .mockResolvedValueOnce(toolHeavyPage(4000, 200))
      .mockResolvedValueOnce(index([3880, 4000]))
      // Older page at offset 100 with 120 raw rows ends at 220 >= 200 (contiguous!),
      // even though it also folds into only 2 ChatMessages (100 + 2 < 200).
      .mockResolvedValueOnce(toolHeavyPage(3880, 100))

    const mounted = mount('stored-tools')

    await act(async () => {
      await mounted.window.revealRow(4000, new AbortController().signal)
    })

    const beforePrepend = vi.fn()
    let grew = false
    await act(async () => {
      grew = (await mounted.window.expandWindow(beforePrepend)) === true
    })

    expect(grew).toBe(true)
    expect(beforePrepend).toHaveBeenCalledOnce()
    const rowIds = mounted.window.currentMessages?.map(message => message.rowId) ?? []
    expect(rowIds).toContain(3880)
    expect(rowIds).toContain(4000)
  })
})

describe('paging newer from an open history window', () => {
  it('pages newer display rows forward from endOffset without replacing the live store and retires at EOF', async () => {
    const olderStylePage = (startRow: number, offset: number, count: number) => ({
      session_id: 'stored-newer',
      pagination: { limit: 120, offset, order: 'oldest', returned: count },
      messages: Array.from({ length: count }, (_, idx) => ({
        id: startRow + idx,
        role: 'user' as const,
        content: `prompt ${startRow + idx}`,
        timestamp: startRow + idx
      }))
    })

    const api = vi
      .spyOn(window.hermesDesktop, 'api')
      .mockResolvedValueOnce({ ...page(4000), pagination: { ...page(4000).pagination, offset: 300, has_newer: true } })
      // Each forward read starts on the window's last row, which proves it continues the window.
      .mockResolvedValueOnce(olderStylePage(4119, 419, 120))
      .mockResolvedValueOnce(olderStylePage(4238, 538, 37))

    const mounted = mount('stored-newer')
    const live = mounted.view.$messages.get()

    await act(async () => {
      await mounted.window.revealRow(4000, new AbortController().signal)
    })
    expect(mounted.window.isHistorical).toBe(true)
    expect(mounted.window.newerAvailable).toBe(true)

    let grew = false
    await act(async () => {
      grew = (await mounted.window.expandNewerWindow()) === true
    })
    expect(grew).toBe(true)
    expect(mounted.window.currentMessages?.map(m => m.rowId)).toHaveLength(239)
    expect(mounted.window.currentMessages?.at(-1)?.rowId).toBe(4238)
    expect(mounted.window.newerAvailable).toBe(true)

    await act(async () => {
      grew = (await mounted.window.expandNewerWindow()) === true
    })
    expect(grew).toBe(true)
    expect(mounted.window.currentMessages?.map(m => m.rowId)).toHaveLength(275)
    expect(mounted.window.currentMessages?.at(-1)?.rowId).toBe(4274)
    expect(mounted.window.newerAvailable).toBe(false)
    expect(await mounted.window.expandNewerWindow()).toBe(false)
    expect(mounted.view.$messages.get()).toBe(live)

    const paths = api.mock.calls.map(call => call[0].path)
    expect(paths[1]).toContain('/messages?')
    expect(paths[1]).toContain('order=oldest')
    expect(paths[1]).toContain('offset=419')
    expect(paths[1]).toContain('include_compacted=true')
    expect(paths[2]).toContain('offset=538')
  })

  it('falls back to the next timeline prompt when multi-segment offset paging lands at or behind the current window', async () => {
    // One turn fills the whole window, so re-reading its prompt cannot get further.
    const api = routeLineage('stored-lineage', [
      [3960, 40],
      [4000, 120],
      [4200, 120]
    ])

    const mounted = mount('stored-lineage')

    await act(async () => {
      await mounted.window.revealRow(4000, new AbortController().signal)
    })

    let grew = false
    await act(async () => {
      grew = (await mounted.window.expandNewerWindow()) === true
    })

    expect(grew).toBe(true)
    expect(mounted.window.currentMessages?.at(-1)?.rowId).toBe(4319)
    expect(mounted.window.newerAvailable).toBe(false)
    expect(api.mock.calls.at(-1)?.[0].path).toContain('around?row_id=4200')
  })

  it('finishes a turn the page limit cut before moving on when offset paging lands behind the window', async () => {
    // The window holds turn 4000 and the first 60 rows of turn 4060 (100 rows).
    routeLineage('stored-cut-turn', [
      [3960, 40],
      [4000, 60],
      [4060, 100],
      [4160, 120]
    ])
    const mounted = mount('stored-cut-turn')

    await act(async () => {
      await mounted.window.revealRow(4000, new AbortController().signal)
    })
    expect(mounted.window.currentMessages?.at(-1)?.rowId).toBe(4119)

    let grew = false
    await act(async () => {
      grew = (await mounted.window.expandNewerWindow()) === true
    })

    expect(grew).toBe(true)
    // The rest of turn 4060 follows the rows already on screen; nothing is skipped or repeated.
    expect(mounted.window.currentMessages?.map(message => message.rowId)).toEqual(
      Array.from({ length: 180 }, (_, index) => 4000 + index)
    )
    expect(mounted.window.newerAvailable).toBe(true)
  })

  it('re-reads from the last prompt mark when the window ends past a background notice', async () => {
    // Row 4100 renders as a user row, but the index does not list it and /around cannot start on it.
    routeLineage(
      'stored-notice',
      [
        [3960, 40],
        [4000, 60],
        [4060, 100],
        [4160, 120]
      ],
      { notices: [4100] }
    )
    const mounted = mount('stored-notice')

    await act(async () => {
      await mounted.window.revealRow(4000, new AbortController().signal)
    })
    expect(mounted.window.currentMessages?.at(-1)?.rowId).toBe(4119)

    let grew = false
    await act(async () => {
      grew = (await mounted.window.expandNewerWindow()) === true
    })

    expect(grew).toBe(true)
    expect(mounted.window.currentMessages?.map(message => message.rowId)).toEqual(
      Array.from({ length: 180 }, (_, index) => 4000 + index)
    )
  })

  it('re-reads from the last prompt when a lineage shift overlaps the window by part of a page', async () => {
    // 50 ancestor rows: the forward read lands 50 rows inside the window, in the
    // middle of a tool-heavy turn the page limit cut.
    routeLineage(
      'stored-overlap',
      [
        [3960, 40],
        [4000, 60],
        [4060, 100],
        [4160, 120]
      ],
      { ancestors: 50, toolTurns: [4060] }
    )
    const mounted = mount('stored-overlap')

    await act(async () => {
      await mounted.window.revealRow(4000, new AbortController().signal)
    })
    await act(async () => {
      await mounted.window.expandNewerWindow()
    })

    // Turn 4060's 49 calls each render once, with their results.
    const transcript = [...(mounted.window.currentMessages ?? [])]

    const calls = coalesceToolOnlyAssistants(transcript, createToolMergeCache()).flatMap(message =>
      message.parts.flatMap(part => (part.type === 'tool-call' ? [part] : []))
    )

    expect(calls.map(call => call.toolCallId)).toEqual(Array.from({ length: 49 }, (_, index) => `c${4061 + 2 * index}`))
    expect(calls.every(call => Object.hasOwn(call, 'result'))).toBe(true)
  })

  it('keeps offering newer rows when the prompt index cannot name the next prompt yet', async () => {
    // One 200-row turn: the window and a re-read of its prompt end at the same row.
    routeLineage(
      'stored-incomplete',
      [
        [3960, 40],
        [4000, 200],
        [4200, 120]
      ],
      { incompleteIndex: true }
    )
    const mounted = mount('stored-incomplete')

    await act(async () => {
      await mounted.window.revealRow(4000, new AbortController().signal)
    })
    const selected = mounted.window.currentMessages

    let grew = true
    await act(async () => {
      grew = (await mounted.window.expandNewerWindow()) === true
    })

    expect(grew).toBe(false)
    expect(mounted.window.currentMessages).toBe(selected)
    // An unfinished lookup is not the end of the session: a later read can still continue.
    expect(mounted.window.newerAvailable).toBe(true)
  })
})

interface LineageOptions {
  /** Rows the forward offset read counts before the resolved session's (default 200). */
  ancestors?: number
  incompleteIndex?: boolean
  /** Rows that are background notices: user rows the prompt index does not list. */
  notices?: number[]
  /** Turns whose replies are tool calls, each answered by the next row. */
  toolTurns?: number[]
}

function lineageRow(prompt: number, index: number, count: number, options: LineageOptions): SessionMessage {
  const id = prompt + index
  const base = { id, timestamp: id }

  if (index === 0) {
    return { ...base, role: 'user', content: `prompt ${prompt}` }
  }

  if (options.notices?.includes(id)) {
    return { ...base, role: 'user', content: `notice ${id}` }
  }

  if (!options.toolTurns?.includes(prompt) || index === count - 1) {
    return { ...base, role: 'assistant', content: `reply ${id}` }
  }

  return index % 2
    ? {
        ...base,
        role: 'assistant',
        content: '',
        tool_calls: [{ id: `c${id}`, function: { name: 'terminal', arguments: '{}' } }]
      }
    : { ...base, role: 'tool', tool_call_id: `c${id - 1}`, tool_name: 'terminal', content: `out ${id}` }
}

/**
 * A rotated lineage behind one session: `/around` and the prompt index count the
 * resolved session's rows (`turns`, as [prompt row id, row count]), while the
 * forward `/messages` offset read also counts the ancestor rows first. Reads are
 * answered by route, so a test does not depend on their order.
 */
function routeLineage(storedId: string, turns: [number, number][], options: LineageOptions = {}) {
  const rows = turns.flatMap(([prompt, count]) =>
    Array.from({ length: count }, (_, index) => lineageRow(prompt, index, count, options))
  )

  const ancestors = Array.from({ length: options.ancestors ?? 200 }, (_, index) => ({
    id: 1000 + index,
    role: 'user' as const,
    content: `ancestor ${1000 + index}`,
    timestamp: 1000 + index
  }))

  const lineage = [...ancestors, ...rows]
  const prompts = turns.map(([prompt]) => prompt)

  return vi.spyOn(window.hermesDesktop, 'api').mockImplementation(async ({ path }: { path: string }) => {
    const url = new URL(path, 'http://test')

    if (url.pathname.endsWith('/messages/around')) {
      const rowId = Number(url.searchParams.get('row_id'))

      // The backend answers 404 for a row that is not a prompt.
      if (!prompts.includes(rowId)) {
        throw new Error(`404: ${rowId} is not a prompt`)
      }

      const start = rows.findIndex(row => row.id === rowId)
      const messages = rows.slice(start, start + 120)

      return {
        session_id: storedId,
        pagination: {
          has_older: start > 0,
          has_newer: start + messages.length < rows.length,
          limit: 120,
          offset: start,
          returned: messages.length,
          order: 'oldest'
        },
        messages
      }
    }

    if (url.pathname.endsWith('/messages')) {
      const offset = Number(url.searchParams.get('offset'))
      const messages = lineage.slice(offset, offset + 120)

      return {
        session_id: storedId,
        pagination: { limit: 120, offset, order: 'oldest', returned: messages.length },
        messages
      }
    }

    if (url.pathname.endsWith('/timeline')) {
      // An incomplete index has not paged as far as the window yet.
      const listed = options.incompleteIndex ? prompts.filter(prompt => prompt <= 4000) : prompts

      return {
        entries: listed.map(rowId => ({ row_id: rowId, preview: `prompt ${rowId}` })),
        pagination: options.incompleteIndex
          ? { next_cursor: 4000, has_more: true }
          : { next_cursor: null, has_more: false }
      }
    }

    throw new Error(`unrouted ${path}`)
  })
}

describe('opening a chat', () => {
  it('shows exactly the store transcript in the commit that opens, switches or clears a chat', () => {
    const $messages = atom<ChatMessage[]>([])

    const view = {
      ...PRIMARY_SESSION_VIEW,
      $messages,
      $runtimeId: atom<string | null>(null),
      $storedId: atom<string | null>('stored')
    }

    const noop = vi.fn()
    const Rows = () => <output>{useAuiState(state => state.thread.messages.map(item => item.id).join())}</output>

    const { container } = render(
      <SessionViewProvider value={view}>
        <ChatRuntimeBoundary
          busy={false}
          onCancel={noop}
          onEdit={noop}
          onReload={noop}
          onThreadMessagesChange={noop}
          suppressMessages={false}
        >
          <Rows />
        </ChatRuntimeBoundary>
      </SessionViewProvider>
    )

    // No timers or queued tasks: whatever is missing here is missing from the frame the browser paints.
    const paint = (next: ChatMessage[]) => {
      act(() => $messages.set(next))

      return container.querySelector('output')?.textContent
    }

    expect(paint([message(1), message(2)])).toBe('live-1,live-2')
    expect(paint([message(3), message(4), message(5)])).toBe('live-3,live-4,live-5')
    expect(paint([])).toBe('')
  })
})


describe('cursor-backed historical pages', () => {
  const cursorPage = (start: number, returned = 120, total = 960) => ({
    ...page(start),
    pagination: {
      ...page(start).pagination,
      returned,
      offset: start - 1,
      total,
      first_cursor: returned ? start : null,
      last_cursor: returned ? start + returned - 1 : null,
      leading_prompt_row_id: returned ? start : null,
      has_older: start > 1,
      has_newer: start + returned - 1 < total
    },
    messages: page(start).messages.slice(0, returned)
  })

  it('retains three raw slices, pages exclusively in both directions and keeps live store untouched', async () => {
    const api = vi.spyOn(window.hermesDesktop, 'api').mockImplementation(async ({ path }) => {
      const query = new URL(path, 'http://test').searchParams
      const start = query.has('row_id') ? Number(query.get('row_id'))
        : query.has('after_cursor') ? Number(query.get('after_cursor')) + 1
        : Number(query.get('before_cursor')) - 120
      return cursorPage(start)
    })
    const mounted = mount()
    const live = mounted.view.$messages.get()
    await act(async () => { await mounted.window.revealRow(1, new AbortController().signal) })
    expect(mounted.window.boundedHistorical).toBe(true)
    const capture = vi.fn()
    for (let i = 0; i < 5; i++) {
      await act(async () => { expect(await mounted.window.expandNewerWindow(capture)).toBe(true) })
      expect(mounted.window.currentMessages!.length).toBeLessThanOrEqual(360)
    }
    expect(capture).toHaveBeenCalledTimes(5)
    expect(mounted.window.currentMessages![0].rowId).toBe(361)
    expect(mounted.window.currentMessages!.at(-1)?.rowId).toBe(720)
    expect(mounted.window.leadingPromptRowId).toBe(361)
    expect(mounted.window.olderAvailable).toBe(true)
    await act(async () => { expect(await mounted.window.expandWindow(capture)).toBe(true) })
    expect(mounted.window.currentMessages![0].rowId).toBe(241)
    expect(mounted.window.currentMessages!.at(-1)?.rowId).toBe(600)
    expect(mounted.window.newerAvailable).toBe(true)
    expect(api.mock.calls.at(-1)?.[0].path).toContain('before_cursor=361')
    expect(mounted.view.$messages.get()).toBe(live)
    act(() => mounted.window.returnToLatest())
    expect(mounted.window.isHistorical).toBe(false)
    expect(mounted.runtime.thread.getState().messages).toHaveLength(120)
  })

  it('folds a tool call and result across adjacent raw pages and tolerates changed display offsets', async () => {
    const api = vi.spyOn(window.hermesDesktop, 'api')
      .mockResolvedValueOnce({
        ...cursorPage(1, 2),
        messages: [{ id: 1, role: 'user', content: 'Ask', timestamp: 1 },
          { id: 2, role: 'assistant', content: '', timestamp: 2,
            tool_calls: [{ id: 'tool-1', function: { name: 'terminal', arguments: '{}' } }] }]
      }).mockResolvedValueOnce({
        ...cursorPage(3, 2),
        pagination: { ...cursorPage(3, 2).pagination, offset: 77, leading_prompt_row_id: 1 },
        messages: [{ id: 3, role: 'tool', content: 'finished result', tool_call_id: 'tool-1', timestamp: 3 },
          { id: 4, role: 'assistant', content: 'Answer', timestamp: 4 }]
      })
    const mounted = mount()
    await act(async () => { await mounted.window.revealRow(1, new AbortController().signal) })
    await act(async () => { expect(await mounted.window.expandNewerWindow()).toBe(true) })
    const tools = mounted.window.currentMessages!.flatMap(message => message.parts)
      .filter(part => part.type === 'tool-call')
    expect(tools).toHaveLength(1)
    expect(tools[0]).toMatchObject({ toolCallId: 'tool-1', result: 'finished result' })
    expect(mounted.window.leadingPromptRowId).toBe(1)
    expect(api.mock.calls.at(-1)?.[0].path).toContain('after_cursor=2')
  })

  it('rejects repeated cursor response without replacing current selection, and safely retries', async () => {
    vi.spyOn(window.hermesDesktop, 'api').mockResolvedValueOnce(cursorPage(1))
      .mockResolvedValueOnce(cursorPage(1)).mockResolvedValueOnce(cursorPage(121))
    const mounted = mount()
    await act(async () => { await mounted.window.revealRow(1, new AbortController().signal) })
    const current = mounted.window.currentMessages
    await act(async () => { expect(await mounted.window.expandNewerWindow()).toBe(false) })
    expect(mounted.window.currentMessages).toBe(current)
    expect(mounted.window.historyFailed).toBe(true)
    await act(async () => { expect(await mounted.window.expandNewerWindow()).toBe(true) })
    expect(mounted.window.historyFailed).toBe(false)
    expect(mounted.window.currentMessages).toHaveLength(240)
  })
})
