import { EventEmitter } from 'node:events'
import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import React, { useCallback, useRef, useState } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { getInputSelection } from '../app/inputSelectionStore.js'
import { resetOverlayState } from '../app/overlayStore.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { shouldDetachEditedHistoryInput, useInputHandlers } from '../app/useInputHandlers.js'
import { type InputCursorSnapshot, TextInput, type TextInputGhostApi } from '../components/textInput.js'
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
  suggestion: string
}

function mountComposer({ columns = 60, history = ['older entry'], initialInput = '', suggestion }: MountOptions) {
  const stdin = new FakeInput()
  const stdout = Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 24 })
  const stateSnap = {
    historyIdx: null as null | number,
    input: initialInput
  }

  function Harness() {
    const [input, setInput] = useState(initialInput)
    const [historyIdx, setHistoryIdx] = useState<null | number>(null)
    const historyRef = useRef<string[]>([...history])
    const historyDraftRef = useRef('')
    const historyDraftCursorRef = useRef<null | number>(null)
    const cursorSnapshotRef = useRef<InputCursorSnapshot | null>(null)
    const liveInputRef = useRef(initialInput)
    const ghostApiRef = useRef<null | TextInputGhostApi>(null)
    const inputGeneration = useRef(0)

    const ghostSuffix =
      historyIdx === null && input.length < suggestion.length && suggestion.startsWith(input)
        ? suggestion.slice(input.length)
        : undefined

    stateSnap.input = input
    stateSnap.historyIdx = historyIdx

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
            setHistoryIdx(null)
            historyDraftRef.current = ''
            historyDraftCursorRef.current = null
          },
          queueDraft: () => '',
          setCompIdx: vi.fn(),
          setHistoryIdx,
          setInput,
          setQueueEdit: vi.fn()
        },
        ghostApiRef,
        liveInputRef,
        refs: {
          historyDraftCursorRef,
          historyDraftRef,
          historyRef,
          inputGeneration,
          queueRef: { current: [] }
        },
        state: {
          completions: [],
          historyIdx,
          input,
          inputBuf: [],
          queueEditIdx: null,
          queuedDisplay: [],
          tokens: []
        },
        suggestion: ghostSuffix ?? null
      },
      gateway: { gw: { isCanonical: true }, rpc: vi.fn() },
      terminal: {
        hasSelection: false,
        scrollRef: { current: null },
        scrollWithSelection: vi.fn(),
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
        cursorSnapshotRef={cursorSnapshotRef}
        ghostApiRef={ghostApiRef}
        ghostSuffix={ghostSuffix}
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

  return { stateSnap, stdin }
}

describe('inline prompt suggestion accept updates edit cursor', () => {
  it('preserves the end-of-suggestion caret across Up/Down history navigation after typing a prefix and accepting with Tab', async () => {
    const suggestion = 'run the tests'
    const { stateSnap, stdin } = mountComposer({
      history: ['previous prompt'],
      suggestion
    })

    stdin.send('run')
    await vi.waitFor(() => expect(stateSnap.input).toBe('run'))
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(3))

    stdin.send('\t')
    await vi.waitFor(() => expect(stateSnap.input).toBe(suggestion))
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(suggestion.length))

    // Up enters history, saving editCursor (13, not the prefix length 3).
    stdin.send('\x1b[A')
    await vi.waitFor(() => expect(stateSnap.input).toBe('previous prompt'))
    expect(stateSnap.historyIdx).toBe(0)

    // Down returns to the accepted draft with the caret still at 13.
    stdin.send('\x1b[B')
    await vi.waitFor(() => expect(stateSnap.input).toBe(suggestion))
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(suggestion.length))
    expect(getInputSelection()?.editCursor).toBe(suggestion.length)
    expect(stateSnap.historyIdx).toBeNull()
  })

  it('preserves the end-of-suggestion caret across Up/Down history navigation after accepting from an empty draft with Right', async () => {
    const suggestion = 'run the tests'
    const { stateSnap, stdin } = mountComposer({
      history: ['previous prompt'],
      suggestion
    })

    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(0))

    stdin.send('\x1b[C')
    await vi.waitFor(() => expect(stateSnap.input).toBe(suggestion))
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(suggestion.length))

    // Up enters history, saving editCursor (13, not the initial 0).
    stdin.send('\x1b[A')
    await vi.waitFor(() => expect(stateSnap.input).toBe('previous prompt'))
    expect(stateSnap.historyIdx).toBe(0)

    // Down returns to the accepted draft with the caret still at 13.
    stdin.send('\x1b[B')
    await vi.waitFor(() => expect(stateSnap.input).toBe(suggestion))
    await vi.waitFor(() => expect(getInputSelection()?.cursor).toBe(suggestion.length))
    expect(getInputSelection()?.editCursor).toBe(suggestion.length)
    expect(stateSnap.historyIdx).toBeNull()
  })
})
