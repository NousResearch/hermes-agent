// The agents overlay neither resets nor answers a pending prompt. Real AppLayout and key handlers.
import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import React from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { GatewayProvider } from '../app/gatewayContext.js'
import type { AppLayoutProps, InputHandlerContext, OverlayState } from '../app/interfaces.js'
import { $composing, getOverlayState, patchOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { useInputHandlers } from '../app/useInputHandlers.js'
import { AppLayout } from '../components/appLayout.js'

const gateway = {
  gw: { publishLocalEvent: () => {}, request: () => new Promise<never>(() => {}), send: () => {} },
  rpc: () => new Promise<never>(() => {})
} as never

const ctx = {
  actions: { die: vi.fn(), interruptTurn: vi.fn(), sys: vi.fn() },
  composer: {
    actions: { clearIn: vi.fn(), pushHistory: vi.fn(), removeQueue: vi.fn(), setCompIdx: vi.fn() },
    refs: { inputRef: { current: null }, scrollRef: { current: null } },
    state: { completions: [], historyIdx: null, input: '', inputBuf: [], queueEditIdx: null, tokens: [] }
  },
  gateway,
  terminal: {
    hasSelection: false,
    scrollRef: { current: null },
    scrollWithSelection: vi.fn(),
    selection: { clearSelection: vi.fn(), copySelection: vi.fn() },
    stdout: { columns: 100, rows: 40 }
  },
  voice: { enabled: false, recordKey: { ctrl: true, key: 'f9' }, recording: false },
  wheelStep: 3
} as unknown as InputHandlerContext

const answerApproval = vi.fn()
const answerApprovalTell = vi.fn()
const answerSecret = vi.fn()
const answerSudo = vi.fn()
const updateInput = vi.fn()

const props = {
  actions: { answerApproval, answerApprovalTell, answerSecret, answerSudo, setStickyPrompt: () => {} },
  composer: {
    cols: 100,
    compIdx: 0,
    completions: [],
    empty: true,
    input: '',
    inputBuf: [],
    pagerPageSize: 10,
    queuedDisplay: [],
    updateInput,
    voiceRecordKey: { ctrl: true, key: 'f9' }
  },
  mouseTracking: 'off',
  progress: { showProgressArea: false },
  status: { cwdLabel: '~', sessionTitle: '', statusColor: 'green', voiceLabel: '' },
  transcript: {
    historyItems: [],
    scrollRef: { current: null },
    virtualHistory: { bottomSpacer: 0, end: 0, measureRef: () => () => {}, offsets: [], start: 0, topSpacer: 0 },
    virtualRows: []
  }
} as unknown as AppLayoutProps

function App() {
  useInputHandlers(ctx)

  return (
    <GatewayProvider value={gateway}>
      <AppLayout {...props} />
    </GatewayProvider>
  )
}

const approval = { command: 'rm -rf /tmp/x', description: 'cleanup', requestId: 'a-1' } as OverlayState['approval']

const batch = {
  ...approval,
  jobs: [
    { index: 0, name: 'keep', summary: 'keep' },
    { index: 1, name: 'drop', summary: 'drop' }
  ],
  kind: 'schedule'
} as unknown as OverlayState['approval']

describe('agents overlay over a pending prompt', () => {
  let view: ReturnType<typeof renderSync> | undefined

  afterEach(() => {
    view?.unmount()
    view = undefined
    $composing.set(false)
    resetOverlayState()
    vi.clearAllMocks()
  })

  const tick = () => new Promise(resolve => setTimeout(resolve, 50))

  // The prompt arrives after the app mounts, as in a session; `send` is one terminal read.
  const start = async (prompt: Partial<OverlayState>) => {
    const stdin = Object.assign(new PassThrough(), { isTTY: true, ref() {}, setRawMode() {}, unref() {} })
    const stdout = Object.assign(new PassThrough(), { columns: 100, isTTY: false, rows: 40 })
    stdout.resume()
    view = renderSync(<App />, {
      exitOnCtrlC: false,
      patchConsole: false,
      stderr: new PassThrough() as unknown as NodeJS.WriteStream,
      stdin: stdin as unknown as NodeJS.ReadStream,
      stdout: stdout as unknown as NodeJS.WriteStream
    })
    await tick()
    patchOverlayState(prompt)
    await tick()

    return async (keys: string) => {
      stdin.write(keys)
      await tick()
    }
  }

  it('keeps the unchecked job of a batch approval unchecked', async () => {
    const send = await start({ approval: batch })
    await send('2')
    await send('\x14')
    expect(getOverlayState().agents).toBe(true)
    await send('\x14')
    expect(getOverlayState().agents).toBe(false)
    await send('\r')
    expect(answerApproval.mock.calls).toEqual([['once', [0]]])
  })

  it('keeps the typed instruction and takes no key while the overlay is open', async () => {
    const send = await start({ approval })
    await send('5')
    await send('use ls')
    await send('\x14')
    await send('zz')
    await send('\r')
    await send('\x14')
    expect(getOverlayState().agents).toBe(false)
    expect(answerApprovalTell).not.toHaveBeenCalled()
    await send('\r')
    expect(answerApprovalTell.mock.calls).toEqual([['use ls']])
  })

  it.each([
    ['Ctrl+C', '\x03'],
    ['a choice number', '1']
  ])('does not answer when Ctrl+T and %s arrive in one read', async (_name, key) => {
    const send = await start({ approval })
    await send(`\x14${key}`)
    expect(getOverlayState().agents).toBe(key !== '\x03')
    expect(answerApproval).not.toHaveBeenCalled()
    expect(getOverlayState().approval).toBe(approval)
  })

  it('does not answer when the closing Ctrl+T and a choice number arrive in one read', async () => {
    const send = await start({ approval })
    await send('\x14')
    await send('\x141')
    expect(getOverlayState().agents).toBe(false)
    expect(answerApproval).not.toHaveBeenCalled()
  })

  it('gives a hidden job suggestion no text for the message box', async () => {
    const send = await start({ approval: { ...batch!, optional: true } })
    await send('\x14what is 17?')
    await send('zz')
    await send('\r')
    await send('\x14')
    expect(getOverlayState().agents).toBe(false)
    expect(updateInput).not.toHaveBeenCalled()
    expect(answerApproval).not.toHaveBeenCalled()
    await send('w')
    expect(updateInput).toHaveBeenCalledTimes(1)
  })

  it('keeps a job suggestion when Ctrl+C closes the overlay opened from the message box', async () => {
    const suggestion = { ...batch!, optional: true }
    const send = await start({ approval: suggestion })
    $composing.set(true)
    await tick()
    await send('\x14')
    expect(getOverlayState().agents).toBe(true)
    await send('\x03')
    expect(getOverlayState().agents).toBe(false)
    expect(getOverlayState().approval).toBe(suggestion)
  })

  it('closes again on two Ctrl+T in one read', async () => {
    const send = await start({ approval })
    await send('\x14\x14')
    expect(getOverlayState().agents).toBe(false)
    expect(getOverlayState().approval).toBe(approval)
  })

  // A credential request can arrive while the overlay is open.
  it.each([
    ['sudo', 'Ctrl+C', '\x03'],
    ['sudo', 'Esc', '\x1b'],
    ['secret', 'Ctrl+C', '\x03'],
    ['vaultCode', 'Ctrl+C', '\x03'],
    ['vaultSaveLogin', 'Ctrl+C', '\x03'],
    ['vaultUnlock', 'Ctrl+C', '\x03']
  ] as const)('does not decline a hidden %s prompt on %s', async (kind, _name, key) => {
    const request = { envVar: 'X', requestId: 'r-1', site: 's' } as never
    const send = await start({ agents: true })
    patchOverlayState({ [kind]: request })
    await tick()
    await send(key)
    await tick() // A lone Esc is held until the parser knows that no sequence follows.
    expect(getOverlayState().agents).toBe(false)
    expect(getOverlayState()[kind]).toBe(request)
  })

  it.each([
    ['sudo', answerSudo],
    ['secret', answerSecret]
  ] as const)('gives a hidden %s prompt no typed key', async (kind, answer) => {
    const send = await start({ agents: true })
    patchOverlayState({ [kind]: { envVar: 'X', prompt: 'p', requestId: 'r-1' } })
    await tick()
    await send('abc')
    await send('\r')
    expect(answer).not.toHaveBeenCalled()
    await send('\x03')
    await send('\r')
    expect(answer.mock.calls.map(call => call.at(-1))).toEqual([''])
  })

  it.each([
    ['one read', ['\x14\x03']],
    ['two reads', ['\x14', '\x03']]
  ])('keeps a confirm prompt when Ctrl+C closes the overlay, %s', async (_name, reads) => {
    const confirm = { onConfirm: vi.fn(), title: 'sure?' }
    const send = await start({ confirm })

    for (const read of reads) {
      await send(read)
    }

    expect(getOverlayState().agents).toBe(false)
    expect(getOverlayState().confirm).toBe(confirm)
  })
})
