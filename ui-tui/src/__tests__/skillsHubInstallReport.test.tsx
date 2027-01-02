import { PassThrough } from 'stream'

import type * as HermesInk from '@hermes/ink'
import { renderSync, stringWidth } from '@hermes/ink'
import { stripAnsi } from '@hermes/shared/ansi'
import React from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

type InputHandler = (input: string, key: Record<string, boolean>) => void

const input = vi.hoisted(() => ({ handlers: [] as InputHandler[] }))

// PassThrough stdin has no raw mode; the last render's handlers are the live ones (overlay keys, then the hub's).
vi.mock('@hermes/ink', async importOriginal => ({
  ...(await importOriginal<typeof HermesInk>()),
  useInput: (handler: InputHandler) => {
    input.handlers.push(handler)
  }
}))

import { GatewayProvider } from '../app/gatewayContext.js'
import { $overlayState, patchOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { FloatingOverlays } from '../components/appOverlays.js'
import type { GatewayClient } from '../gatewayClient.js'

const COLS = 80 // after a resize during the install
const PAGE = 10

const report = ['Verdict: CAUTION', ...Array.from({ length: 30 }, (_, i) => `finding ${i} ${'x'.repeat(120)}`)].join(
  '\n'
)

// useStdout hands out the process's own stdout.
const terminal = Object.getOwnPropertyDescriptor(process.stdout, 'columns')
const resize = (columns: number) =>
  Object.defineProperty(process.stdout, 'columns', { configurable: true, value: columns })

afterEach(() =>
  terminal
    ? Object.defineProperty(process.stdout, 'columns', terminal)
    : Reflect.deleteProperty(process.stdout, 'columns')
)

beforeEach(() => {
  resize(120)
  input.handlers = []
  resetOverlayState()
})

it.each([
  ['opens the report of an install in the pager', report, false],
  ['closes as before when the gateway sends none', undefined, false],
  ['leaves a hub reopened after Ctrl+C during the install alone', report, true]
])('%s', async (_name, log, dismissed) => {
  let answerInspect = (_reply: unknown) => {}
  let answerInstall = (_reply: unknown) => {}
  const inspected = new Promise(resolve => (answerInspect = resolve))
  const installed = new Promise(resolve => (answerInstall = resolve))

  const request = vi.fn((_method: string, { action }: { action: string }): Promise<unknown> => {
    if (action === 'list') {
      return Promise.resolve({ skills: { notes: ['foo'] } })
    }

    return action === 'inspect' ? inspected : installed
  })

  const stdout = new PassThrough()
  const noop = () => {}
  let output = ''

  Object.assign(stdout, { columns: 120, isTTY: false, rows: 40 })
  stdout.on('data', chunk => {
    output += chunk.toString()
  })
  patchOverlayState({ skillsHub: true })

  const view = renderSync(
    <GatewayProvider value={{ gw: { request } as unknown as GatewayClient, rpc: vi.fn() as never }}>
      <FloatingOverlays
        cols={120}
        compIdx={0}
        completions={[]}
        nativeMode
        onActiveSessionClose={() => Promise.resolve(null)}
        onActiveSessionSelect={noop}
        onModelSelect={noop}
        onNewLiveSession={noop}
        onNewPromptSession={noop}
        onResumeSelect={noop}
        pagerPageSize={PAGE}
      />
    </GatewayProvider>,
    {
      patchConsole: false,
      stderr: new PassThrough() as unknown as NodeJS.WriteStream,
      stdin: Object.assign(new PassThrough(), { isTTY: false }) as unknown as NodeJS.ReadStream,
      stdout: stdout as unknown as NodeJS.WriteStream
    }
  )

  const press = (ch: string, key: Record<string, boolean> = {}) => input.handlers.at(-1)!(ch, key)

  try {
    await vi.waitFor(() => expect(stripAnsi(output)).toContain('notes'))
    press('', { return: true })
    await vi.waitFor(() => expect(stripAnsi(output)).toContain('foo'))
    press('', { return: true })
    await vi.waitFor(() => expect(stripAnsi(output)).toContain('reinstall'))
    press('x')
    await vi.waitFor(() => expect(request).toHaveBeenCalledWith('skills.manage', { action: 'install', query: 'foo' }))

    if (dismissed) {
      output = ''
      patchOverlayState({ skillsHub: false })
      await new Promise(resolve => setTimeout(resolve))
      patchOverlayState({ skillsHub: true })
      await vi.waitFor(() => expect(request.mock.calls.filter(([, p]) => p.action === 'list')).toHaveLength(2))
    }

    resize(COLS)
    answerInstall({ installed: true, log, name: 'foo' })
    await installed
    await vi.waitFor(() => expect($overlayState.get().skillsHub).toBe(dismissed))

    const pager = $overlayState.get().pager

    if (!log || dismissed) {
      expect(pager).toBeNull()

      return
    }

    // The pager scrolls by line: one wider than the screen would push others out of reach.
    expect(pager!.lines.join('').replaceAll(' ', '')).toBe(report.replaceAll(/\s/g, ''))
    expect(Math.max(...pager!.lines.map(line => stringWidth(line)))).toBeLessThanOrEqual(COLS - 6)
    await vi.waitFor(() => expect(stripAnsi(output)).toContain('CAUTION'))
    expect(stripAnsi(output)).not.toContain('finding 29')

    // Details of a skill asked for earlier arrive late: they must not label this report.
    answerInspect({ info: { name: 'another-skill' } })
    patchOverlayState(prev => ({ ...prev, pager: { ...prev.pager!, offset: prev.pager!.lines.length - PAGE } }))
    await vi.waitFor(() => expect(stripAnsi(output)).toContain('finding 29'))
    expect(stripAnsi(output)).not.toContain('another-skill')
  } finally {
    view.unmount()
    view.cleanup()
  }
})
