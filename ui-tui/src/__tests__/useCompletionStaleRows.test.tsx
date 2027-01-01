import { EventEmitter } from 'node:events'
import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import React, { useRef, useState } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { resetOverlayState } from '../app/overlayStore.js'
import { setSlashCatalog } from '../app/slashCatalog.js'
import { resetUiState } from '../app/uiStore.js'
import { useInputHandlers } from '../app/useInputHandlers.js'
import { useSubmission } from '../app/useSubmission.js'
import { TextInput } from '../components/textInput.js'
import { useCompletion } from '../hooks/useCompletion.js'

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

afterEach(() => {
  unmount()
  setSlashCatalog(null)
  resetUiState()
  resetOverlayState()
})

// The real composer input, completion hook, Tab handler and submit, over a gateway that offers `/new` for
// `/` and `/status` for `/sta`.
function mount(
  request: (method: string, params: { text?: string; word?: string }) => Promise<Record<string, unknown>> = async (
    _method,
    { text }
  ) => ({
    items:
      text === '/'
        ? [{ display: '/new', text: '/new' }]
        : text === '/sta'
          ? [{ display: '/status', text: '/status' }]
          : [],
    replace_from: 1
  })
) {
  const stdin = new FakeInput()
  const stdout = Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 24 })
  const seen = { input: '', rows: [] as string[], slash: vi.fn((_command: string) => true) }

  const gw = { isCanonical: false, request } as any

  function Harness() {
    const [input, setInput] = useState('')
    const liveInputRef = useRef('')
    const slashRef = useRef(seen.slash)
    const submitRef = useRef<(value: string) => void>(() => {})
    const completion = useCompletion(input, false, gw)
    const queueRef = useRef([])
    const state = { ...completion, historyIdx: null, input, inputBuf: [], queuedDisplay: [], queueEditIdx: null, tokens: [] }

    const actions = {
      clearIn: () => setInput(''),
      collapsePaste: (value: string) => value,
      pushHistory: vi.fn(),
      setInput,
      setInputBuf: vi.fn(),
      setQueueEdit: vi.fn()
    }

    seen.input = input
    seen.rows = completion.completions.map(row => row.text)

    const { submit } = useSubmission({
      appendMessage: vi.fn(),
      composerActions: actions,
      composerRefs: { queueEditRef: { current: null }, queueRef, tokensRef: { current: [] } },
      composerState: state,
      gw,
      setLastUserMsg: vi.fn(),
      slashRef,
      submitRef,
      sys: vi.fn()
    } as any)

    useInputHandlers({
      actions: { countPrompts: () => 0, dispatchSubmission: vi.fn(), openBacktrack: vi.fn(), sys: vi.fn() },
      composer: { actions, liveInputRef, refs: { queueRef }, state, suggestion: null },
      gateway: { gw },
      terminal: { hasSelection: false, stdout },
      voice: { recordKey: 'ctrl+b' },
      wheelStep: 3
    } as any)

    return <TextInput columns={60} liveValueRef={liveInputRef} onChange={setInput} onSubmit={submit} value={input} />
  }

  const instance = renderSync(<Harness />, {
    exitOnCtrlC: false,
    patchConsole: false,
    stdin: stdin as any,
    stdout: stdout as any
  })

  unmount = () => instance.unmount()

  return { seen, stdin }
}

it.each([
  ['Tab', '\t'],
  ['Enter', '\r']
])('letters and %s in one read never apply the row offered for the older text', async (_name, key) => {
  const { seen, stdin } = mount()
  stdin.send('/')
  await vi.waitFor(() => expect(seen.rows[0]).toBe('/new'))

  stdin.send(`zzqx${key}`)

  if (key === '\t') {
    await vi.waitFor(() => expect(seen.rows).toEqual([]))
    expect(seen.input).toBe('/zzqx')
  } else {
    await vi.waitFor(() => expect(seen.slash).toHaveBeenCalled())
    expect(seen.slash.mock.calls[0]![0]).toBe('/zzqx')
  }
})

it.each([
  ['Tab', '\t'],
  ['Enter', '\r']
])('%s still takes the highlighted row once the menu matches the text', async (_name, key) => {
  const { seen, stdin } = mount()
  stdin.send('/sta')
  await vi.waitFor(() => expect(seen.rows).toEqual(['/status']))

  stdin.send(key)
  await vi.waitFor(() => expect(seen.input).toBe('/status'))
  expect(seen.slash).not.toHaveBeenCalled()
})

it('Enter before the menu catches up keeps a partial name instead of running the command it expands to', async () => {
  setSlashCatalog({ canon: { '/undo': '/undo' } } as any)
  const { seen, stdin } = mount()
  stdin.send('/')
  await vi.waitFor(() => expect(seen.rows[0]).toBe('/new'))

  stdin.send('und\r')
  await vi.waitFor(() => expect(seen.rows).toEqual([])) // the menu for `/und` has landed
  expect(seen.input).toBe('/und')
  expect(seen.slash).not.toHaveBeenCalled()
})

it('Tab quotes a spaced complete.path pick through useCompletion', async () => {
  const { seen, stdin } = mount(async (method, { word }) => ({
    items:
      method === 'complete.path' && word === '@file:re'
        ? [{ display: 'report (final).txt', text: '@file:report (final).txt' }]
        : []
  }))

  stdin.send('@file:re')
  await vi.waitFor(() => expect(seen.rows).toEqual(['@file:`report (final).txt`']))
  stdin.send('\t')
  await vi.waitFor(() => expect(seen.input).toBe('@file:`report (final).txt`'))
})

it('Tab keeps a paren folder unquoted so typing on keeps browsing', async () => {
  const { seen, stdin } = mount(async (method, { word }) => {
    if (method !== 'complete.path') {
      return { items: [] }
    }

    if (word === '@folder:app/') {
      return { items: [{ display: '(auth)/', text: '@folder:app/(auth)/' }] }
    }

    if (word === '@folder:app/(auth)/lo') {
      return { items: [{ display: 'login/', text: '@folder:app/(auth)/login/' }] }
    }

    return { items: [] }
  })

  stdin.send('@folder:app/')
  await vi.waitFor(() => expect(seen.rows).toEqual(['@folder:app/(auth)/']))
  stdin.send('\t')
  await vi.waitFor(() => expect(seen.input).toBe('@folder:app/(auth)/'))
  stdin.send('lo')
  await vi.waitFor(() => expect(seen.rows).toEqual(['@folder:app/(auth)/login/']))
})
