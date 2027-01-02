import { EventEmitter } from 'node:events'
import { PassThrough } from 'node:stream'

import { renderSync, useInput, useStdin } from '@hermes/ink'
import React, { useCallback, useRef, useState } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { getInputSelection, placeInputCursor, takeInputCursor } from '../app/inputSelectionStore.js'
import { patchOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import {
  shouldDetachEditedHistoryInput,
  shouldFallThroughForScroll,
  useInputHandlers
} from '../app/useInputHandlers.js'
import { shouldPassThroughToGlobalHandler, TextInput } from '../components/textInput.js'
import { DEFAULT_VOICE_RECORD_KEY, isShiftArrowChord } from '../lib/platform.js'

class FakeInput extends EventEmitter {
  chunks: string[] = []
  isRaw = false
  isTTY = true
  readableLength = 0
  ref = vi.fn()
  unref = vi.fn()
  setEncoding = vi.fn()
  setRawMode = vi.fn()

  read() {
    const next = this.chunks.shift() ?? null
    this.readableLength = this.chunks.length

    return next
  }

  send(data: string) {
    this.chunks.push(data)
    this.readableLength = this.chunks.length
    this.emit('readable')
  }
}

const settle = (ms = 25) => new Promise(resolve => setTimeout(resolve, ms))

let unmount = () => {}

beforeEach(() => {
  // Drain any stale placement left by a previous test before starting.
  takeInputCursor('')
  resetUiState()
  resetOverlayState()
  patchUiState({ busy: false, sid: 'owner' })
})

afterEach(() => {
  unmount()
  unmount = () => {}
  takeInputCursor('')
  resetUiState()
  resetOverlayState()
})

interface MountOptions {
  columns?: number
  completions?: string[]
  history?: string[]
  ignoreVerticalArrows?: boolean
  initialInput?: string
  queued?: string[]
}

function mountComposer(opts: MountOptions = {}) {
  const columns = opts.columns ?? 5
  const initialHistory = opts.history ?? ['older entry']
  const initialInput = opts.initialInput ?? ''
  const initialQueued = opts.queued ?? []
  const initialCompletions = opts.completions ?? []
  const stdin = new FakeInput()
  const stdout = Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 24 })
  const scrollWithSelection = vi.fn()
  const setCompIdx = vi.fn()
  const dispatchSubmission = vi.fn()

  let emitter: EventEmitter | null = null
  const controls = {
    clearIn: () => {},
    simulateSubmit: () => {}
  }
  const stateSnap = {
    historyDraft: '',
    historyDraftCursor: null as null | number,
    historyIdx: null as null | number,
    input: initialInput,
    inputGeneration: 0,
    queueEditIdx: null as null | number
  }

  function Harness() {
    const [input, setInput] = useState(initialInput)
    const [historyIdx, setHistoryIdx] = useState<null | number>(null)
    const [queueEditIdx, setQueueEditIdx] = useState<null | number>(null)
    const [queued] = useState<string[]>(initialQueued)
    const [completions] = useState<string[]>(initialCompletions)
    const historyRef = useRef<string[]>([...initialHistory])
    const historyDraftRef = useRef('')
    const historyDraftCursorRef = useRef<null | number>(null)
    const liveInputRef = useRef(initialInput)
    const inputGeneration = useRef(0)
    const { inputEmitter } = useStdin()

    emitter = inputEmitter
    stateSnap.input = input
    stateSnap.historyIdx = historyIdx
    stateSnap.historyDraft = historyDraftRef.current
    stateSnap.historyDraftCursor = historyDraftCursorRef.current
    stateSnap.queueEditIdx = queueEditIdx
    stateSnap.inputGeneration = inputGeneration.current

    const clearIn = useCallback(() => {
      setInput('')
      setQueueEditIdx(null)
      setHistoryIdx(null)
      historyDraftRef.current = ''
      historyDraftCursorRef.current = null
    }, [])

    controls.clearIn = clearIn
    controls.simulateSubmit = () => {
      // useSubmission.ts clears composer state via clearIn() on submit.
      clearIn()
    }

    const updateInput = useCallback(
      (next: string | ((prev: string) => string)) => {
        setInput(prev => {
          const value = typeof next === 'function' ? next(prev) : next

          if (shouldDetachEditedHistoryInput(historyIdx, historyRef.current, value)) {
            historyDraftRef.current = value
            historyDraftCursorRef.current = null
            setHistoryIdx(null)
          }

          return value
        })
      },
      [historyIdx]
    )

    useInputHandlers({
      actions: {
        appendMessage: vi.fn(),
        cancelClarify: vi.fn(),
        countPrompts: () => 0,
        die: vi.fn(),
        dispatchSubmission,
        guardBusySessionSwitch: () => false,
        newSession: vi.fn(),
        openBacktrack: vi.fn(),
        sys: vi.fn()
      },
      composer: {
        actions: {
          clearIn,
          queueDraft: (idx: number) => queued[idx] ?? '',
          setCompIdx,
          setHistoryIdx,
          setInput,
          setQueueEdit: setQueueEditIdx
        },
        liveInputRef,
        refs: {
          historyDraftCursorRef,
          historyDraftRef,
          historyRef,
          inputGeneration,
          queueRef: { current: queued }
        },
        state: {
          completions,
          historyIdx,
          input,
          inputBuf: [],
          queueEditIdx,
          queuedDisplay: queued,
          tokens: []
        }
      },
      gateway: { gw: { isCanonical: true }, rpc: vi.fn() },
      terminal: {
        hasSelection: false,
        scrollRef: { current: null },
        scrollWithSelection,
        selection: { clearSelection: vi.fn(), copySelection: vi.fn() },
        stdout
      },
      voice: {
        enabled: false,
        recordKey: DEFAULT_VOICE_RECORD_KEY,
        recording: false,
        setProcessing: vi.fn(),
        setRecording: vi.fn(),
        setVoiceEnabled: vi.fn(),
        setVoiceTts: vi.fn()
      },
      wheelStep: 3
    } as any)

    return (
      <TextInput
        columns={columns}
        ignoreVerticalArrows={opts.ignoreVerticalArrows}
        liveValueRef={liveInputRef}
        onChange={updateInput}
        value={input}
        voiceRecordKey={DEFAULT_VOICE_RECORD_KEY}
      />
    )
  }

  const instance = renderSync(<Harness />, {
    exitOnCtrlC: false,
    patchConsole: false,
    stdin: stdin as any,
    stdout: stdout as any
  })

  unmount = () => instance.unmount()

  const sendWithRawOverride = (
    baseSeq: string,
    override: { raw?: string; sequence?: string; shift?: boolean }
  ) => {
    const patch = (ev: { key?: { shift?: boolean }; keypress?: { raw?: string; sequence?: string } }) => {
      if (ev.key) {
        ev.key.shift = override.shift ?? false
      }

      if (ev.keypress) {
        if ('raw' in override) {
          ev.keypress.raw = override.raw
        }

        if ('sequence' in override) {
          ev.keypress.sequence = override.sequence
        }
      }

      emitter?.removeListener('input', patch)
    }

    emitter!.prependListener('input', patch)
    stdin.send(baseSeq)
  }

  return {
    controls,
    instance,
    scrollWithSelection,
    sendWithRawOverride,
    setCompIdx,
    stateSnap,
    stdin
  }
}

describe('edgeCase15850: raw Shift+Arrow vs plain/Alt/Ctrl/Super/kitty sequences', () => {
  const baseKey = {
    downArrow: false,
    pageDown: false,
    pageUp: false,
    shift: false,
    upArrow: false,
    wheelDown: false,
    wheelUp: false
  }
  const up = { ...baseKey, upArrow: true }
  const down = { ...baseKey, downArrow: true }

  it('matches CSI and kitty Shift+Up/Down across raw and sequence fields', () => {
    for (const seq of [
      '\x1b[1;2A',
      '\x1b[2A',
      '\x1b[1;2:1A',
      '\x1b[1;2:2A',
      '\x1b[57352;2u',
      '\x1b[57352;2:1u'
    ]) {
      expect(isShiftArrowChord(up, { keypress: { raw: seq } })).toBe(true)
      expect(isShiftArrowChord(up, { keypress: { raw: '\x1b[A', sequence: seq } })).toBe(true)
      expect(shouldFallThroughForScroll(up, false, { keypress: { sequence: seq } })).toBe(true)
      expect(shouldPassThroughToGlobalHandler('', up as any, undefined, { keypress: { sequence: seq } })).toBe(true)
    }

    for (const seq of [
      '\x1b[1;2B',
      '\x1b[2B',
      '\x1b[1;2:1B',
      '\x1b[1;2:2B',
      '\x1b[57353;2u',
      '\x1b[57353;2:1u'
    ]) {
      expect(isShiftArrowChord(down, { keypress: { raw: seq } })).toBe(true)
      expect(shouldFallThroughForScroll(down, false, { keypress: { raw: seq } })).toBe(true)
      expect(shouldPassThroughToGlobalHandler('', down as any, undefined, { keypress: { raw: seq } })).toBe(true)
    }
  })

  it('rejects plain, SS3, Alt, Ctrl, combined modifiers, horizontal arrows, and malformed/empty events', () => {
    const negatives = [
      '\x1b[A',
      '\x1b[B',
      '\x1bOA',
      '\x1bOB',
      '\x1b[1;3A',
      '\x1b[1;3B',
      '\x1b[1;4A',
      '\x1b[1;5A',
      '\x1b[1;5B',
      '\x1b[1;6A',
      '\x1b[1;7A',
      '\x1b[1;8A',
      '\x1b[1;9A',
      '\x1b[1;10A',
      '\x1b[1;20A',
      '\x1b[1;2C',
      '\x1b[1;2D',
      '\x1b[57352;3u',
      '\x1b[57352;5u',
      '\x1b[57352;6u',
      '\x1b[1;2',
      '\x1b[;2',
      ''
    ]

    for (const raw of negatives) {
      expect(isShiftArrowChord(up, { keypress: { raw } }), raw).toBe(false)
      expect(isShiftArrowChord(down, { keypress: { raw } }), raw).toBe(false)
      expect(shouldFallThroughForScroll(up, false, { keypress: { raw } }), raw).toBe(false)
      expect(shouldPassThroughToGlobalHandler('', up as any, undefined, { keypress: { raw } }), raw).toBe(false)
    }

    for (const event of [undefined, {}, { keypress: {} }, { keypress: { raw: undefined, sequence: undefined } }]) {
      expect(isShiftArrowChord(up, event)).toBe(false)
      expect(isShiftArrowChord(down, event)).toBe(false)
    }

    // Non-vertical keys never match even when raw carries Shift+Up or key.shift is true.
    expect(isShiftArrowChord(baseKey, { keypress: { raw: '\x1b[1;2A' } })).toBe(false)
    expect(isShiftArrowChord({ ...baseKey, shift: true }, { keypress: { raw: '\x1b[1;2A' } })).toBe(false)
  })

  it('rejects malformed Shift+Arrow sequence with trailing digit (\\x1b[1;2A0)', () => {
    expect(isShiftArrowChord(up, { keypress: { raw: '\x1b[1;2A0' } })).toBe(false)
  })

  it('rejects non-CSI strings containing ";2A" when key.shift is false', () => {
    expect(isShiftArrowChord(up, { keypress: { raw: 'foo;2A' } })).toBe(false)
  })

  it('does not scroll on kitty key-release sequences (:3) through the terminal parser', async () => {
    const { scrollWithSelection, stdin } = mountComposer({
      columns: 40,
      history: ['older'],
      initialInput: 'draft'
    })

    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(5))

    stdin.send('\x1b[1;2:3A')
    stdin.send('\x1b[57352;2:3u')
    await settle()

    expect(scrollWithSelection).not.toHaveBeenCalled()
  })
})

describe('edgeCase15850: history exit paths and draft cursor lifecycle', () => {
  it('preserves pre-climb edit cursor across multiple history entries and soft-wrapped recalled entries', async () => {
    const { stateSnap, stdin } = mountComposer({
      columns: 5,
      history: ['oldest', '1234567890'],
      initialInput: 'abcdefghij'
    })

    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(10))

    // Climb draft row 1 (10) -> row 0 (4); editCursor stays 10.
    stdin.send('\x1b[A')
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(4))

    // Row 0 -> enters history index 1 ("1234567890"), saving draft cursor 10.
    stdin.send('\x1b[A')
    await vi.waitFor(() => expect(stateSnap.input).toBe('1234567890'))
    expect(stateSnap.historyIdx).toBe(1)
    expect(stateSnap.historyDraftCursor).toBe(10)

    // Climb recalled entry's visual rows without leaving history or clobbering saved draft cursor.
    stdin.send('\x1b[A')
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(4))
    expect(stateSnap.historyIdx).toBe(1)
    expect(stateSnap.historyDraftCursor).toBe(10)

    // Row 0 of recalled entry -> moves to index 0 ("oldest").
    stdin.send('\x1b[A')
    await vi.waitFor(() => expect(stateSnap.input).toBe('oldest'))
    expect(stateSnap.historyIdx).toBe(0)
    expect(stateSnap.historyDraftCursor).toBe(10)

    // Down back through index 1 (row 0 -> row 1 -> draft).
    stdin.send('\x1b[B')
    await vi.waitFor(() => expect(stateSnap.input).toBe('1234567890'))
    expect(stateSnap.historyIdx).toBe(1)

    stdin.send('\x1b[B')
    await vi.waitFor(() => expect(stateSnap.input).toBe('abcdefghij'))
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(10))
    expect(stateSnap.historyIdx).toBeNull()
    expect(stateSnap.historyDraftCursor).toBeNull()
  })

  it('updates saved edit cursor if user moves Left on row 0 after climbing Up', async () => {
    const { stateSnap, stdin } = mountComposer({
      columns: 5,
      history: ['prev'],
      initialInput: 'abcdefghij'
    })

    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(10))

    stdin.send('\x1b[A')
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(4))

    // Explicit Left on row 0 establishes a new edit cursor (3).
    stdin.send('\x1b[D')
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(3))

    stdin.send('\x1b[A')
    await vi.waitFor(() => expect(stateSnap.input).toBe('prev'))
    expect(stateSnap.historyDraftCursor).toBe(3)

    stdin.send('\x1b[B')
    await vi.waitFor(() => expect(stateSnap.input).toBe('abcdefghij'))
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(3))
  })

  it('detaches history when backspacing a recalled entry even if the result matches another history entry', async () => {
    const { stateSnap, stdin } = mountComposer({
      columns: 40,
      history: ['foo', 'foob'],
      initialInput: 'my draft'
    })

    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(8))
    stdin.send('\x1b[D\x1b[D\x1b[D')
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(5))

    // Recall 'foob' (index 1).
    stdin.send('\x1b[A')
    await vi.waitFor(() => expect(stateSnap.input).toBe('foob'))
    expect(stateSnap.historyIdx).toBe(1)
    expect(stateSnap.historyDraftCursor).toBe(5)

    // Backspace turns 'foob' into 'foo' (matches history[0], differs from history[1]).
    stdin.send('\x7f')
    await vi.waitFor(() => expect(stateSnap.input).toBe('foo'))
    await vi.waitFor(() => expect(stateSnap.historyIdx).toBeNull())
    expect(stateSnap.historyDraftCursor).toBeNull()

    // Down must NOT jump to 'my draft' or restore stale cursor 5.
    stdin.send('\x1b[B')
    await settle()
    expect(stateSnap.input).toBe('foo')
    expect(getInputSelection()?.cursor).toBe(3)
  })

  it('clears saved draft cursor on clearIn while browsing history', async () => {
    const { controls, stateSnap, stdin } = mountComposer({
      columns: 40,
      history: ['recalled'],
      initialInput: 'draft value'
    })

    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(11))
    stdin.send('\x1b[D\x1b[D\x1b[D\x1b[D')
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(7))

    stdin.send('\x1b[A')
    await vi.waitFor(() => expect(stateSnap.input).toBe('recalled'))
    expect(stateSnap.historyDraftCursor).toBe(7)

    controls.clearIn()
    await vi.waitFor(() => expect(stateSnap.input).toBe(''))
    expect(stateSnap.historyIdx).toBeNull()
    expect(stateSnap.historyDraftCursor).toBeNull()

    // Typing and moving cursor afterwards works normally with no stuck suppression.
    stdin.send('hello')
    await vi.waitFor(() => expect(stateSnap.input).toBe('hello'))
    stdin.send('\x1b[D\x1b[D')
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(3))
  })

  it('clears saved draft cursor on submit (clearIn) while browsing history', async () => {
    const { controls, stateSnap, stdin } = mountComposer({
      columns: 40,
      history: ['recalled'],
      initialInput: 'draft value'
    })

    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(11))
    stdin.send('\x1b[D\x1b[D')
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(9))

    stdin.send('\x1b[A')
    await vi.waitFor(() => expect(stateSnap.input).toBe('recalled'))
    expect(stateSnap.historyDraftCursor).toBe(9)

    controls.simulateSubmit()
    await vi.waitFor(() => expect(stateSnap.input).toBe(''))
    expect(stateSnap.historyIdx).toBeNull()
    expect(stateSnap.historyDraftCursor).toBeNull()

    stdin.send('new')
    await vi.waitFor(() => expect(stateSnap.input).toBe('new'))
    stdin.send('\x1b[D')
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(2))
  })

  it('clears saved draft cursor when queue cycling runs', async () => {
    const { stateSnap, stdin } = mountComposer({
      columns: 40,
      history: ['recalled'],
      initialInput: 'draft value',
      queued: ['queued item']
    })

    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(11))
    stdin.send('\x1b[D\x1b[D\x1b[D')
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(8))

    // With queued items present, Up calls cycleQueue(1) (before cycleHistory(-1))
    // which clears historyIdx and historyDraftCursorRef and loads the queued item.
    stdin.send('\x1b[A')
    await vi.waitFor(() => expect(stateSnap.input).toBe('queued item'))
    expect(stateSnap.historyIdx).toBeNull()
    expect(stateSnap.historyDraftCursor).toBeNull()
    expect(stateSnap.queueEditIdx).toBe(0)

    // Subsequent cursor movement works normally.
    stdin.send('\x1b[D\x1b[D')
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(9))
  })

  it('consumes pending cursor placement and restores draft cursor even when draft equals the recalled history entry', async () => {
    const { stateSnap, stdin } = mountComposer({
      columns: 40,
      history: ['same text'],
      initialInput: 'same text'
    })

    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(9))

    // Position edit cursor at offset 3 before browsing history.
    stdin.send('\x1b[D\x1b[D\x1b[D\x1b[D\x1b[D\x1b[D')
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(3))

    // Up recalls the identical entry 'same text' (saving draft cursor 3).
    stdin.send('\x1b[A')
    await vi.waitFor(() => expect(stateSnap.historyIdx).toBe(0))
    expect(stateSnap.historyDraftCursor).toBe(3)

    // Move cursor to offset 7 while viewing the recalled entry.
    stdin.send('\x1b[C\x1b[C\x1b[C\x1b[C')
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(7))

    // Down returns to the draft ('same text'): cursor must restore to 3, and
    // placeInputCursor must NOT be left dangling in inputSelectionStore.
    stdin.send('\x1b[B')
    await vi.waitFor(() => expect(stateSnap.historyIdx).toBeNull())
    await settle()

    expect(getInputSelection()?.cursor).toBe(3)
  })

  it('does not leak an unconsumed placeInputCursor slot when draft equals the recalled history entry', async () => {
    const { stateSnap, stdin } = mountComposer({
      columns: 40,
      history: ['same text'],
      initialInput: 'same text'
    })

    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(9))
    stdin.send('\x1b[D\x1b[D\x1b[D\x1b[D\x1b[D\x1b[D')
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(3))

    stdin.send('\x1b[A')
    await vi.waitFor(() => expect(stateSnap.historyIdx).toBe(0))

    stdin.send('\x1b[B')
    await vi.waitFor(() => expect(stateSnap.historyIdx).toBeNull())
    await settle()

    // Because value === vRef.current ('same text'), TextInput returns early before
    // calling takeInputCursor(value), leaving the placement dangling in inputSelectionStore.
    expect(takeInputCursor('same text')).toBeUndefined()
  })
})

describe('edgeCase15850: raw Shift+Arrow with completions, overlays, and ignoreVerticalArrows', () => {
  it('cycles completions instead of scrolling transcript on raw and reported Shift+Up/Down while completions are open', async () => {
    const { scrollWithSelection, sendWithRawOverride, setCompIdx } = mountComposer({
      columns: 40,
      completions: ['/help', '/history'],
      initialInput: '/h'
    })

    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(2))

    // Raw CSI Shift+Up with key.shift === false cycles completions and does not scroll.
    sendWithRawOverride('\x1b[A', { raw: '\x1b[1;2A', sequence: '\x1b[1;2A', shift: false })
    await vi.waitFor(() => expect(setCompIdx).toHaveBeenCalledTimes(1))
    expect(scrollWithSelection).not.toHaveBeenCalled()

    // Raw CSI Shift+Down with key.shift === false cycles completions and does not scroll.
    sendWithRawOverride('\x1b[B', { raw: '\x1b[1;2B', sequence: '\x1b[1;2B', shift: false })
    await vi.waitFor(() => expect(setCompIdx).toHaveBeenCalledTimes(2))
    expect(scrollWithSelection).not.toHaveBeenCalled()

    // Raw kitty CSI-u Shift+Up with key.shift === false cycles completions and does not scroll.
    sendWithRawOverride('\x1b[A', { raw: '\x1b[57352;2u', sequence: '\x1b[57352;2u', shift: false })
    await vi.waitFor(() => expect(setCompIdx).toHaveBeenCalledTimes(3))
    expect(scrollWithSelection).not.toHaveBeenCalled()

    // Matches key.shift === true behaviour on main.
    sendWithRawOverride('\x1b[B', { raw: '\x1b[1;2B', sequence: '\x1b[1;2B', shift: true })
    await vi.waitFor(() => expect(setCompIdx).toHaveBeenCalledTimes(4))
    expect(scrollWithSelection).not.toHaveBeenCalled()

    // Control: plain Up also cycles completions and does not scroll.
    sendWithRawOverride('\x1b[A', { raw: '\x1b[A', sequence: '\x1b[A', shift: false })
    await vi.waitFor(() => expect(setCompIdx).toHaveBeenCalledTimes(5))
    await settle()
    expect(scrollWithSelection).not.toHaveBeenCalled()
  })

  it('scrolls transcript when Shift+Arrow is carried only in keypress.sequence', async () => {
    const { scrollWithSelection, sendWithRawOverride } = mountComposer({
      columns: 5,
      history: ['older'],
      initialInput: 'abcdefghij'
    })

    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(10))

    sendWithRawOverride('\x1b[A', { raw: '\x1b[A', sequence: '\x1b[1;2A', shift: false })
    await vi.waitFor(() => expect(scrollWithSelection).toHaveBeenCalledWith(-1))
    expect(getInputSelection()?.cursor).toBe(10)

    sendWithRawOverride('\x1b[B', { raw: '\x1b[B', sequence: '\x1b[1;2B', shift: false })
    await vi.waitFor(() => expect(scrollWithSelection).toHaveBeenCalledWith(1))
    expect(getInputSelection()?.cursor).toBe(10)
  })

  it('does not scroll transcript for Alt+Up, Ctrl+Up, or plain Up', async () => {
    const { scrollWithSelection, sendWithRawOverride } = mountComposer({
      columns: 5,
      history: ['older'],
      initialInput: 'abcdefghij'
    })

    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(10))

    sendWithRawOverride('\x1b[A', { raw: '\x1b[1;3A', shift: false })
    sendWithRawOverride('\x1b[A', { raw: '\x1b[1;5A', shift: false })
    sendWithRawOverride('\x1b[A', { raw: '\x1b[A', shift: false })
    await settle()
    expect(scrollWithSelection).not.toHaveBeenCalled()
  })

  it('scrolls transcript on raw Shift+Arrow while clarify overlay is active, and ignores plain Up', async () => {
    const { scrollWithSelection, sendWithRawOverride, stateSnap } = mountComposer({
      columns: 40,
      history: ['older'],
      initialInput: 'draft'
    })

    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(5))
    patchOverlayState({
      clarify: {
        choices: ['a', 'b'],
        onAnswer: vi.fn(),
        question: 'Pick one'
      } as any
    })
    await settle()

    sendWithRawOverride('\x1b[A', { raw: '\x1b[1;2A', shift: false })
    await vi.waitFor(() => expect(scrollWithSelection).toHaveBeenCalledWith(-1))

    sendWithRawOverride('\x1b[A', { raw: '\x1b[A', shift: false })
    await settle()
    expect(scrollWithSelection).toHaveBeenCalledTimes(1)
    expect(stateSnap.historyIdx).toBeNull()
  })

  it('keeps other TextInput instances unaffected by placeInputCursor for another value or out-of-range cursor', async () => {
    const stdin = new FakeInput()
    const stdout = Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 24 })

    function Secondary({ value }: { value: string }) {
      const [val, setVal] = useState(value)

      React.useEffect(() => {
        setVal(value)
      }, [value])

      return <TextInput columns={20} onChange={setVal} value={val} />
    }

    const instance = renderSync(<Secondary value="alpha" />, {
      exitOnCtrlC: false,
      patchConsole: false,
      stdin: stdin as any,
      stdout: stdout as any
    })

    unmount = () => instance.unmount()

    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(5))

    // Wrong value: must NOT apply, AND must be consumed.
    placeInputCursor('composer draft', 1)
    instance.rerender(<Secondary value="beta" />)
    await vi.waitFor(() => expect(getInputSelection()?.value).toBe('beta'))
    expect(getInputSelection()?.cursor).toBe(4)
    expect(takeInputCursor('composer draft')).toBeUndefined()

    // Out-of-range positive cursor placed for the matching value must clamp cleanly.
    placeInputCursor('gamma', 99)
    instance.rerender(<Secondary value="gamma" />)
    await vi.waitFor(() => expect(getInputSelection()?.value).toBe('gamma'))
    expect(getInputSelection()?.cursor).toBe(5)

    // Negative cursor placed for the matching value must clamp cleanly to 0.
    placeInputCursor('delta', -5)
    instance.rerender(<Secondary value="delta" />)
    await vi.waitFor(() => expect(getInputSelection()?.value).toBe('delta'))
    expect(getInputSelection()?.cursor).toBe(0)
  })

  it('honors ignoreVerticalArrows for plain Up/Down and still passes raw Shift+Up to owner/global handler', async () => {
    const stdin = new FakeInput()
    const stdout = Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 24 })
    const seen: string[] = []
    let emitter: EventEmitter | null = null

    function OverlayForm() {
      const [value, setValue] = useState('abcdefghij')
      const { inputEmitter } = useStdin()

      emitter = inputEmitter
      useInput((_ch, key, event) => {
        if (key.upArrow) {
          seen.push(isShiftArrowChord(key, event) ? 'shift-up' : 'up')
        }

        if (key.downArrow) {
          seen.push(isShiftArrowChord(key, event) ? 'shift-down' : 'down')
        }
      })

      return <TextInput columns={5} ignoreVerticalArrows onChange={setValue} value={value} />
    }

    const instance = renderSync(<OverlayForm />, {
      exitOnCtrlC: false,
      patchConsole: false,
      stdin: stdin as any,
      stdout: stdout as any
    })

    unmount = () => instance.unmount()

    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(10))

    stdin.send('\x1b[A')
    stdin.send('\x1b[B')

    const patch = (ev: { key?: { shift?: boolean }; keypress?: { raw?: string; sequence?: string } }) => {
      if (ev.key) {
        ev.key.shift = false
      }

      if (ev.keypress) {
        ev.keypress.raw = '\x1b[1;2A'
        ev.keypress.sequence = '\x1b[1;2A'
      }

      emitter?.removeListener('input', patch)
    }

    emitter!.prependListener('input', patch)
    stdin.send('\x1b[A')

    await vi.waitFor(() => expect(seen).toEqual(['up', 'down', 'shift-up']))
    expect(getInputSelection()?.cursor).toBe(10)
  })
})
