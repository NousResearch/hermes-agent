import { EventEmitter } from 'node:events'
import { PassThrough } from 'node:stream'

import { renderSync, stringWidth } from '@hermes/ink'
import React, { useRef, useState } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $backtrackPrime } from '../app/backtrackStore.js'
import { createGatewayEventHandler } from '../app/createGatewayEventHandler.js'
import { resetOverlayState } from '../app/overlayStore.js'
import {
  $promptSuggestion,
  type ComposerSuggestionInputs,
  paintedPromptSuggestion,
  resetPromptSuggestion
} from '../app/promptSuggestionStore.js'
import { getUiState, patchUiState, resetUiState } from '../app/uiStore.js'
import { useInputHandlers } from '../app/useInputHandlers.js'
import { useSessionLifecycle } from '../app/useSessionLifecycle.js'
import { composerHint, PROMPT_SUGGESTION_KEY_HINT } from '../components/appLayout.js'
import { TextInput } from '../components/textInput.js'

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

const IDLE: ComposerSuggestionInputs = { blocked: false, busy: false, hasDraft: false, sid: 'owner' }
const painted = (composer: Partial<ComposerSuggestionInputs> = {}) =>
  paintedPromptSuggestion($promptSuggestion.get(), { ...IDLE, ...composer })

const handler = () =>
  createGatewayEventHandler({
    composer: { setInput: vi.fn() },
    gateway: { gw: { isCanonical: true, request: vi.fn(async () => null) }, rpc: vi.fn(async () => null) },
    session: { colsRef: { current: 80 }, newSession: vi.fn() },
    submission: { submitRef: { current: vi.fn() } },
    system: { sys: vi.fn() },
    transcript: { appendMessage: vi.fn(), panel: vi.fn(), setHistoryItems: vi.fn() },
    voice: { setProcessing: vi.fn(), setRecording: vi.fn(), setVoiceEnabled: vi.fn() }
  } as any)

const frame = (type: string, payload: object, session_id = 'owner') => ({ payload, session_id, type }) as any

let unmount = () => {}

beforeEach(() => {
  resetUiState()
  resetOverlayState()
  resetPromptSuggestion()
  patchUiState({ busy: false, sid: 'owner' })
  $backtrackPrime.set(null)
})

afterEach(() => {
  unmount()
  unmount = () => {}
  resetPromptSuggestion()
  $backtrackPrime.set(null)
  resetUiState()
  resetOverlayState()
})

it('paints the gateway suggestion once its turn finished, as a dim one-row ghost with a Tab hint', () => {
  const onEvent = handler()

  onEvent(frame('message.start', { turn_id: 't1' }))
  onEvent(frame('prompt.suggestion', { text: 'too early', turn_id: 't1' }))
  expect(painted()).toBeNull()

  onEvent(frame('message.complete', { text: 'done' }))
  onEvent(frame('prompt.suggestion', { text: 'run the tests', turn_id: 't1' }))
  expect(painted()).toBe('run the tests')

  expect(composerHint('', false, '', painted(), 80)).toBe('run the tests' + PROMPT_SUGGESTION_KEY_HINT)
  // A long ghost is cut so the key hint still fits the single input row.
  expect(composerHint('', false, '', 'x'.repeat(200), 40)).toHaveLength(40 - 1)
  expect(composerHint('', false, 'busy hint', null, 80)).toBe('busy hint')
})

it('a draft, a running turn or a blocking prompt hides the ghost; an emptied draft shows it again', () => {
  const onEvent = handler()

  onEvent(frame('message.start', { turn_id: 't1' }))
  onEvent(frame('message.complete', { text: 'done' }))
  onEvent(frame('prompt.suggestion', { text: 'run the tests', turn_id: 't1' }))

  expect(painted({ hasDraft: true })).toBeNull()
  expect(painted({ busy: true })).toBeNull()
  expect(painted({ blocked: true })).toBeNull()
  expect(painted({ hasDraft: false })).toBe('run the tests')
})

it('a stale turn id, a newer turn or another session never paints', () => {
  const onEvent = handler()

  onEvent(frame('message.start', { turn_id: 't1' }))
  onEvent(frame('message.complete', { text: 'one' }))
  onEvent(frame('message.start', { turn_id: 't2' }))
  onEvent(frame('message.complete', { text: 'two' }))
  onEvent(frame('prompt.suggestion', { text: 'for the old turn', turn_id: 't1' }))
  expect(painted()).toBeNull()

  onEvent(frame('prompt.suggestion', { text: 'for the new turn', turn_id: 't2' }))
  expect(painted()).toBe('for the new turn')

  // The next turn's start retires it.
  onEvent(frame('message.start', { turn_id: 't3' }))
  expect(painted()).toBeNull()

  // Another session's frames never reach this composer, and a switch never inherits a ghost.
  onEvent(frame('message.complete', { text: 'three' }))
  onEvent(frame('prompt.suggestion', { text: 'other session', turn_id: 't3' }, 'other'))
  expect(painted()).toBeNull()
  onEvent(frame('prompt.suggestion', { text: 'mine', turn_id: 't3' }))
  expect(painted({ sid: 'other' })).toBeNull()
})

it('a resume of the same session drops the old ghost but keeps a running turn’s, and a cleared view drops it', async () => {
  const onEvent = handler()
  const offer = () => {
    onEvent(frame('message.start', { turn_id: 't1' }))
    onEvent(frame('message.complete', { text: 'done' }))
    onEvent(frame('prompt.suggestion', { text: 'run the tests', turn_id: 't1' }))
    expect(painted()).toBe('run the tests')
  }

  const resume = { info: {}, messages: [], running: false, session_id: 'owner', stored_session_id: 'owner' }
  const gw = {
    isCanonical: true,
    request: vi.fn(async (method: string) => (method === 'session.resume' ? resume : null))
  }
  let lifecycle!: ReturnType<typeof useSessionLifecycle>

  function Harness() {
    lifecycle = useSessionLifecycle({
      colsRef: { current: 80 },
      composerActions: { setComposerTokens: vi.fn() },
      gw,
      panel: vi.fn(),
      rpc: vi.fn(async () => null),
      scrollRef: { current: null },
      setHistoryItems: vi.fn(),
      setLastUserMsg: vi.fn(),
      setSessionStartedAt: vi.fn(),
      setStickyPrompt: vi.fn(),
      setVoiceProcessing: vi.fn(),
      setVoiceRecording: vi.fn(),
      sys: vi.fn()
    } as any)

    return null
  }

  const stdout = Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 24 })
  const instance = renderSync(<Harness />, {
    patchConsole: false,
    stdin: new FakeInput() as any,
    stdout: stdout as any
  })
  unmount = () => instance.unmount()

  offer()
  await lifecycle.resumeById('owner')
  expect(getUiState().sid).toBe('owner')
  expect(painted()).toBeNull()

  onEvent(frame('message.start', { turn_id: 't2' }))
  await lifecycle.resumeById('owner')
  onEvent(frame('message.complete', { text: 'done' }))
  onEvent(frame('prompt.suggestion', { text: 'commit it', turn_id: 't2' }))
  expect(painted()).toBe('commit it')

  offer()
  lifecycle.resetVisibleHistory()
  expect(painted()).toBeNull()
})

/** The real input handler on an idle canonical session's empty composer. */
function mount(suggestion: null | string) {
  const setInput = vi.fn()
  const dispatchSubmission = vi.fn()
  const stdin = new FakeInput()
  const stdout = Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 24 })

  function Harness() {
    useInputHandlers({
      actions: { countPrompts: () => 2, dispatchSubmission, openBacktrack: vi.fn(), sys: vi.fn() },
      composer: {
        actions: { clearIn: vi.fn(), setInput },
        refs: { queueRef: { current: [] } },
        state: { completions: [], historyIdx: null, input: '', inputBuf: [], queueEditIdx: null, tokens: [] },
        suggestion
      },
      gateway: { gw: { isCanonical: true } },
      terminal: { hasSelection: false, stdout },
      voice: { recordKey: 'ctrl+b' },
      wheelStep: 3
    } as any)

    return null
  }

  const instance = renderSync(<Harness />, {
    exitOnCtrlC: false,
    patchConsole: false,
    stdin: stdin as any,
    stdout: stdout as any
  })

  unmount = () => instance.unmount()

  return { dispatchSubmission, setInput, stdin }
}

const primed = () => vi.waitFor(() => expect($backtrackPrime.get()).toEqual({ count: 2, sid: 'owner' }))

it('Tab and Right arrow fill the draft with the ghost and never send it', async () => {
  const { dispatchSubmission, setInput, stdin } = mount('run the tests')

  stdin.send('\t')
  await vi.waitFor(() => expect(setInput).toHaveBeenCalledWith('run the tests'))
  stdin.send('\x1b[C')
  await vi.waitFor(() => expect(setInput).toHaveBeenCalledTimes(2))

  expect(setInput.mock.calls).toEqual([['run the tests'], ['run the tests']])
  expect(dispatchSubmission).not.toHaveBeenCalled()
})

it('accepting a ghost that arrived after Esc primed backtrack ends the prime', async () => {
  const { setInput, stdin } = mount('run the tests')

  $backtrackPrime.set({ count: 2, sid: 'owner' })
  stdin.send('\t')
  await vi.waitFor(() => expect(setInput).toHaveBeenCalledWith('run the tests'))

  expect($backtrackPrime.get()).toBeNull()
})

it('Esc dismisses the painted ghost and still primes backtrack', async () => {
  const onEvent = handler()

  onEvent(frame('message.start', { turn_id: 't1' }))
  onEvent(frame('message.complete', { text: 'done' }))
  onEvent(frame('prompt.suggestion', { text: 'run the tests', turn_id: 't1' }))

  const { setInput, stdin } = mount(painted())

  stdin.send('\x1b')
  await primed()

  expect(painted()).toBeNull()
  expect(setInput).not.toHaveBeenCalled()
})

it('without a ghost, Tab and Right arrow do nothing new and Esc still primes backtrack', async () => {
  const { setInput, stdin } = mount(null)

  stdin.send('\t')
  stdin.send('\x1b[C')
  stdin.send('\x1b')
  // Input is handled in order: once the Esc primed, the Tab and Right arrow were already handled.
  await primed()

  expect(setInput).not.toHaveBeenCalled()
})

it('typing followed by Tab or Right in one stdin read never overwrites the typed draft', async () => {
  const stdin = new FakeInput()
  const stdout = Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 24 })
  let latest = ''

  function Harness() {
    const [input, setInput] = useState('')
    const liveInputRef = useRef('')

    latest = input
    useInputHandlers({
      actions: { countPrompts: () => 2, dispatchSubmission: vi.fn(), openBacktrack: vi.fn(), sys: vi.fn() },
      composer: {
        actions: { clearIn: vi.fn(), setInput },
        liveInputRef,
        refs: { queueRef: { current: [] } },
        state: { completions: [], historyIdx: null, input, inputBuf: [], queueEditIdx: null, tokens: [] },
        suggestion: 'run the tests'
      },
      gateway: { gw: { isCanonical: true } },
      terminal: { hasSelection: false, stdout },
      voice: { recordKey: 'ctrl+b' },
      wheelStep: 3
    } as any)

    return <TextInput columns={60} liveValueRef={liveInputRef} onChange={setInput} value={input} />
  }

  const instance = renderSync(<Harness />, {
    exitOnCtrlC: false,
    patchConsole: false,
    stdin: stdin as any,
    stdout: stdout as any
  })

  unmount = () => instance.unmount()

  // One stdin read carrying a typed character followed immediately by Tab and Right arrow:
  // TextInput's liveValueRef updates synchronously on 'a', so neither Tab nor Right accepts.
  stdin.send('a\t\x1b[C')
  await vi.waitFor(() => expect(latest).toBe('a'))
  expect(latest).not.toBe('run the tests')
})

it('clips wide CJK suggestions by terminal cells so the Tab hint stays on one row', () => {
  const columns = 20
  const hint = composerHint('', false, '', 'テストを全部実行して確認してください', columns)

  expect(hint.endsWith(PROMPT_SUGGESTION_KEY_HINT)).toBe(true)
  expect(stringWidth(hint)).toBeLessThanOrEqual(columns)
})
