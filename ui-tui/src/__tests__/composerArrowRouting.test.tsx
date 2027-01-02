import { EventEmitter } from 'node:events'
import { PassThrough } from 'node:stream'

import { renderSync, useInput, useStdin } from '@hermes/ink'
import React, { useCallback, useRef, useState } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { getInputSelection, placeInputCursor, takeInputCursor } from '../app/inputSelectionStore.js'
import { patchOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { shouldDetachEditedHistoryInput, useInputHandlers } from '../app/useInputHandlers.js'
import { type InputCursorSnapshot, TextInput } from '../components/textInput.js'
import { DEFAULT_VOICE_RECORD_KEY } from '../lib/platform.js'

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
  resetUiState()
  resetOverlayState()
  patchUiState({ busy: false, sid: 'owner' })
})

afterEach(() => {
  unmount()
  unmount = () => {}
  resetUiState()
  resetOverlayState()
})

interface MountOptions {
  columns?: number
  history?: string[]
  initialInput?: string
  queued?: string[]
}

function mountComposer(opts: MountOptions = {}) {
  const columns = opts.columns ?? 5
  const initialHistory = opts.history ?? ['older entry']
  const initialInput = opts.initialInput ?? ''
  const initialQueued = opts.queued ?? []
  const stdin = new FakeInput()
  const stdout = Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 24 })
  const scrollWithSelection = vi.fn()

  let emitter: EventEmitter | null = null
  let setComposerMounted: (mounted: boolean) => void = () => {}
  const stateSnap = {
    historyDraftCursor: null as null | number,
    historyIdx: null as null | number,
    input: initialInput,
    queueEditIdx: null as null | number
  }

  function Harness() {
    const [input, setInput] = useState(initialInput)
    const [historyIdx, setHistoryIdx] = useState<null | number>(null)
    const [queueEditIdx, setQueueEditIdx] = useState<null | number>(null)
    const [composerMounted, setMounted] = useState(true)
    const historyRef = useRef<string[]>([...initialHistory])
    const historyDraftRef = useRef('')
    const historyDraftCursorRef = useRef<null | number>(null)
    const cursorSnapshotRef = useRef<InputCursorSnapshot | null>(null)
    const liveInputRef = useRef(initialInput)
    const inputGeneration = useRef(0)
    const { inputEmitter } = useStdin()

    emitter = inputEmitter
    setComposerMounted = setMounted
    stateSnap.input = input
    stateSnap.historyIdx = historyIdx
    stateSnap.historyDraftCursor = historyDraftCursorRef.current
    stateSnap.queueEditIdx = queueEditIdx

    // Mirrors useMainApp.ts updateInput history detachment lifecycle.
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
        dispatchSubmission: vi.fn(),
        guardBusySessionSwitch: () => false,
        newSession: vi.fn(),
        openBacktrack: vi.fn(),
        sys: vi.fn()
      },
      composer: {
        actions: {
          clearIn: () => {
            setInput('')
            setQueueEditIdx(null)
            setHistoryIdx(null)
            historyDraftRef.current = ''
            historyDraftCursorRef.current = null
          },
          queueDraft: (idx: number) => initialQueued[idx] ?? '',
          setCompIdx: vi.fn(),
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
          queueRef: { current: initialQueued }
        },
        state: {
          completions: [],
          historyIdx,
          input,
          inputBuf: [],
          queueEditIdx,
          queuedDisplay: initialQueued,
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

    return composerMounted ? (
      <TextInput
        columns={columns}
        cursorSnapshotRef={cursorSnapshotRef}
        liveValueRef={liveInputRef}
        onChange={updateInput}
        value={input}
        voiceRecordKey={DEFAULT_VOICE_RECORD_KEY}
      />
    ) : null
  }

  const instance = renderSync(<Harness />, {
    exitOnCtrlC: false,
    patchConsole: false,
    stdin: stdin as any,
    stdout: stdout as any
  })

  unmount = () => instance.unmount()

  /**
   * Simulate a terminal whose parser leaves key.shift=false while preserving
   * the raw CSI modifier sequence on event.keypress.raw.
   */
  const sendWithRawOverride = (baseSeq: string, rawOverride: string) => {
    const patch = (ev: { key?: { shift?: boolean }; keypress?: { raw?: string; sequence?: string } }) => {
      if (ev.key) {
        ev.key.shift = false
      }

      if (ev.keypress) {
        ev.keypress.raw = rawOverride
        ev.keypress.sequence = rawOverride
      }

      emitter?.removeListener('input', patch)
    }

    emitter!.prependListener('input', patch)
    stdin.send(baseSeq)
  }

  return {
    remountComposer: async () => {
      setComposerMounted(false)
      await vi.waitFor(() => expect(getInputSelection()).toBeNull())
      setComposerMounted(true)
      await vi.waitFor(() => expect(getInputSelection()).not.toBeNull())
    },
    scrollWithSelection,
    sendWithRawOverride,
    stateSnap,
    stdin
  }
}

describe('combined composer arrow routing (TextInput + useInputHandlers)', () => {
  it('navigates soft-wrapped visual rows without firing history, then preserves edit cursor across history round-trip', async () => {
    // "abcdefghij" at cols=5 → row 0: "abcde", row 1: "fghij". Cursor starts at 10 (end).
    const { stateSnap, stdin } = mountComposer({
      columns: 5,
      history: ['previous prompt'],
      initialInput: 'abcdefghij'
    })

    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(10))

    // Up #1: moves from row 1 (offset 10) to row 0 (offset 4), stopping propagation so history does NOT fire.
    stdin.send('\x1b[A')
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(4))
    expect(stateSnap.input).toBe('abcdefghij')
    expect(stateSnap.historyIdx).toBeNull()

    // Up #2: already on visual row 0 → falls through to history and recalls "previous prompt".
    stdin.send('\x1b[A')
    await vi.waitFor(() => expect(stateSnap.input).toBe('previous prompt'))
    expect(stateSnap.historyIdx).toBe(0)

    // Down: leaves history back to draft and restores the pre-climb edit cursor (10, not 4).
    stdin.send('\x1b[B')
    await vi.waitFor(() => expect(stateSnap.input).toBe('abcdefghij'))
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(10))
    expect(stateSnap.historyIdx).toBeNull()
  })

  it('detaches history when recalled text is edited, discards saved draft cursor, and does not suppress later cursor updates', async () => {
    const { stateSnap, stdin } = mountComposer({
      columns: 40,
      history: ['recalled'],
      initialInput: 'working draft'
    })

    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(13))

    // Move cursor to offset 7 before browsing history.
    stdin.send('\x1b[D\x1b[D\x1b[D\x1b[D\x1b[D\x1b[D')
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(7))

    // Up enters history (saving draft cursor 7).
    stdin.send('\x1b[A')
    await vi.waitFor(() => expect(stateSnap.input).toBe('recalled'))
    expect(stateSnap.historyIdx).toBe(0)

    // Editing recalled text detaches history and clears the saved draft cursor.
    stdin.send('!')
    await vi.waitFor(() => expect(stateSnap.input).toBe('recalled!'))
    await vi.waitFor(() => expect(stateSnap.historyIdx).toBeNull())
    expect(stateSnap.historyDraftCursor).toBeNull()

    // Later cursor updates work normally (never stuck/suppressed).
    stdin.send('\x1b[D\x1b[D\x1b[D')
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(6))

    // Down does NOT jump back to the discarded old draft.
    stdin.send('\x1b[B')
    await settle()
    expect(stateSnap.input).toBe('recalled!')
    expect(getInputSelection()?.cursor).toBe(6)

    // Subsequent history round-trip remembers the NEW edit cursor (6), not the stale 7.
    stdin.send('\x1b[A')
    await vi.waitFor(() => expect(stateSnap.input).toBe('recalled'))
    stdin.send('\x1b[B')
    await vi.waitFor(() => expect(stateSnap.input).toBe('recalled!'))
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(6))
  })

  it('scrolls the transcript on raw Shift+Arrow sequences even when key.shift is false', async () => {
    const { scrollWithSelection, sendWithRawOverride, stateSnap } = mountComposer({
      columns: 5,
      history: ['older'],
      initialInput: 'abcdefghij'
    })

    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(10))

    // Raw CSI Shift+Up with key.shift === false must pass through TextInput and scroll up (-1).
    sendWithRawOverride('\x1b[A', '\x1b[1;2A')
    await vi.waitFor(() => expect(scrollWithSelection).toHaveBeenCalledWith(-1))
    expect(getInputSelection()?.cursor).toBe(10)
    expect(stateSnap.input).toBe('abcdefghij')
    expect(stateSnap.historyIdx).toBeNull()

    // Raw CSI Shift+Down with key.shift === false scrolls down (+1).
    sendWithRawOverride('\x1b[B', '\x1b[1;2B')
    await vi.waitFor(() => expect(scrollWithSelection).toHaveBeenCalledWith(1))
    expect(getInputSelection()?.cursor).toBe(10)

    // Kitty CSI-u Shift+Up with key.shift === false also scrolls up (-1).
    sendWithRawOverride('\x1b[A', '\x1b[57352;2u')
    await vi.waitFor(() => expect(scrollWithSelection).toHaveBeenCalledTimes(3))
    expect(scrollWithSelection).toHaveBeenLastCalledWith(-1)

    // Raw Shift+Up also scrolls while a prompt overlay is blocking the composer.
    patchOverlayState({ confirm: { detail: 'Proceed?', onConfirm: vi.fn(), title: 'Confirm' } })
    await settle()
    sendWithRawOverride('\x1b[A', '\x1b[1;2A')
    await vi.waitFor(() => expect(scrollWithSelection).toHaveBeenCalledTimes(4))
    expect(scrollWithSelection).toHaveBeenLastCalledWith(-1)
    resetOverlayState()

    // Negative: Ctrl+Up raw sequence with key.shift === false must NOT scroll transcript.
    sendWithRawOverride('\x1b[A', '\x1b[1;5A')
    await settle()
    expect(scrollWithSelection).toHaveBeenCalledTimes(4)
  })

  it('keeps other TextInput instances unaffected by composer value-bound placements', async () => {
    const stdin = new FakeInput()
    const stdout = Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 24 })

    function OtherInputHarness({ value }: { value: string }) {
      const [val, setVal] = useState(value)

      React.useEffect(() => {
        setVal(value)
      }, [value])

      return <TextInput columns={40} onChange={setVal} value={val} />
    }

    const instance = renderSync(<OtherInputHarness value="first" />, {
      exitOnCtrlC: false,
      patchConsole: false,
      stdin: stdin as any,
      stdout: stdout as any
    })

    unmount = () => instance.unmount()

    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(5))

    // A placement made for another value ("composer draft") must NOT move this input's cursor.
    placeInputCursor('composer draft', 2)
    instance.rerender(<OtherInputHarness value="other field" />)
    await vi.waitFor(() => expect(getInputSelection()?.value).toBe('other field'))
    expect(getInputSelection()?.cursor).toBe('other field'.length)
  })

  it('preserves ignoreVerticalArrows so TextInput leaves Up/Down to its owner', async () => {
    const stdin = new FakeInput()
    const stdout = Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 24 })
    const ownerArrows: string[] = []

    function FormHarness() {
      const [value, setValue] = useState('abcdefghij')

      useInput((_ch, key) => {
        if (key.upArrow) {
          ownerArrows.push('up')
        }

        if (key.downArrow) {
          ownerArrows.push('down')
        }
      })

      return <TextInput columns={5} ignoreVerticalArrows onChange={setValue} value={value} />
    }

    const instance = renderSync(<FormHarness />, {
      exitOnCtrlC: false,
      patchConsole: false,
      stdin: stdin as any,
      stdout: stdout as any
    })

    unmount = () => instance.unmount()

    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(10))

    stdin.send('\x1b[A')
    stdin.send('\x1b[B')
    await vi.waitFor(() => expect(ownerArrows).toEqual(['up', 'down']))
    // TextInput must NOT have moved the cursor off offset 10.
    expect(getInputSelection()?.cursor).toBe(10)
  })

  it('keeps visual-row Up/Down routing order-independent after TextInput unmounts and remounts behind the global listener', async () => {
    const { remountComposer, stateSnap, stdin } = mountComposer({
      columns: 5,
      history: ['oldest', '1234567890'],
      initialInput: 'abcdefghij'
    })

    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(10))

    // Unmount and remount TextInput so its useInput listener is appended AFTER useInputHandlers.
    await remountComposer()
    expect(getInputSelection()?.cursor).toBe(10)

    // Plain Up from row 1 must move to row 0 without cycling history.
    stdin.send('\x1b[A')
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(4))
    expect(stateSnap.input).toBe('abcdefghij')
    expect(stateSnap.historyIdx).toBeNull()

    // Plain Down from row 0 must move back to row 1 without cycling history.
    stdin.send('\x1b[B')
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(9))
    expect(stateSnap.input).toBe('abcdefghij')
    expect(stateSnap.historyIdx).toBeNull()

    // Climb to row 0 (remembering edit cursor 9), then Up from row 0 recalls history[1] ('1234567890').
    stdin.send('\x1b[A')
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(4))
    stdin.send('\x1b[A')
    await vi.waitFor(() => expect(stateSnap.input).toBe('1234567890'))
    expect(stateSnap.historyIdx).toBe(1)
    expect(stateSnap.historyDraftCursor).toBe(9)

    // Inside a wrapped recalled entry, Up climbs to row 0, and Down moves back to row 1 before exiting history.
    stdin.send('\x1b[A')
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(4))
    expect(stateSnap.historyIdx).toBe(1)

    stdin.send('\x1b[B')
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(9))
    expect(stateSnap.input).toBe('1234567890')
    expect(stateSnap.historyIdx).toBe(1)

    // Down from the last visual row exits history and restores draft + saved edit cursor 9.
    stdin.send('\x1b[B')
    await vi.waitFor(() => expect(stateSnap.input).toBe('abcdefghij'))
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(9))
    expect(stateSnap.historyIdx).toBeNull()
  })

  it('does not cycle queue on wrapped non-boundary rows after composer remount', async () => {
    const { remountComposer, stateSnap, stdin } = mountComposer({
      columns: 5,
      history: ['older'],
      initialInput: 'abcdefghij',
      queued: ['queued item']
    })

    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(10))
    await remountComposer()

    // Up from row 1 moves to row 0 instead of entering queue edit.
    stdin.send('\x1b[A')
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(4))
    expect(stateSnap.input).toBe('abcdefghij')
    expect(stateSnap.queueEditIdx).toBeNull()

    // Down from row 0 moves back to row 1 instead of cycling queue.
    stdin.send('\x1b[B')
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(9))
    expect(stateSnap.input).toBe('abcdefghij')
    expect(stateSnap.queueEditIdx).toBeNull()

    // Up to row 0, then Up from row 0 enters queue edit.
    stdin.send('\x1b[A')
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(4))
    stdin.send('\x1b[A')
    await vi.waitFor(() => expect(stateSnap.input).toBe('queued item'))
    expect(stateSnap.queueEditIdx).toBe(0)
  })

  it('restores saved draft cursor when draft equals the newest recalled history entry (Up/Up/Down/Down)', async () => {
    const { stateSnap, stdin } = mountComposer({
      columns: 40,
      history: ['xyz', 'abc'],
      initialInput: 'abc'
    })

    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(3))

    // Place draft cursor at offset 1 ("a|bc").
    stdin.send('\x1b[D\x1b[D')
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(1))

    // Up -> history[1] ("abc"), Up -> history[0] ("xyz"), Down -> history[1] ("abc", cursor 3), Down -> draft ("abc", cursor 1).
    stdin.send('\x1b[A')
    await vi.waitFor(() => expect(stateSnap.historyIdx).toBe(1))
    stdin.send('\x1b[A')
    await vi.waitFor(() => expect(stateSnap.input).toBe('xyz'))
    expect(stateSnap.historyIdx).toBe(0)

    stdin.send('\x1b[B')
    await vi.waitFor(() => expect(stateSnap.input).toBe('abc'))
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(3))
    expect(stateSnap.historyIdx).toBe(1)

    stdin.send('\x1b[B')
    await vi.waitFor(() => expect(stateSnap.historyIdx).toBeNull())
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(1))
    expect(takeInputCursor('abc')).toBeUndefined()
  })
})
