import { PassThrough } from 'stream'

import type * as HermesInk from '@hermes/ink'
import { renderSync } from '@hermes/ink'
import { stripAnsi } from '@hermes/shared/ansi'
import React from 'react'
import { expect, it, vi } from 'vitest'

type InputHandler = (input: string, key: Record<string, boolean>) => void

const input = vi.hoisted(() => ({ handlers: [] as InputHandler[] }))

// PassThrough stdin has no raw mode; the last render's handlers are the live ones (overlay keys, then the hub's).
vi.mock('@hermes/ink', async importOriginal => ({
  ...(await importOriginal<typeof HermesInk>()),
  useInput: (handler: InputHandler) => {
    input.handlers.push(handler)
  }
}))

import { SkillsHub } from '../components/skillsHub.js'
import type { GatewayClient } from '../gatewayClient.js'
import { DEFAULT_THEME } from '../theme.js'

it.each([
  ['shows the report of an install', 'Verdict: CAUTION', false],
  ['closes as before when the gateway sends none', undefined, true]
])('%s', async (_name, log, closes) => {
  let answerInspect = (_reply: unknown) => {}
  const inspected = new Promise(resolve => (answerInspect = resolve))

  const request = vi.fn((_method: string, params: { action: string }): Promise<unknown> => {
    if (params.action === 'inspect') {
      return inspected
    }

    return Promise.resolve(
      params.action === 'list' ? { skills: { notes: ['foo'] } } : { installed: true, log, name: 'foo' }
    )
  })

  const onClose = vi.fn()
  const stdout = new PassThrough()
  let output = ''

  Object.assign(stdout, { columns: 100, isTTY: false, rows: 40 })
  stdout.on('data', chunk => {
    output += chunk.toString()
  })

  const gw = { request } as unknown as GatewayClient
  const hub = (maxWidth: number) => <SkillsHub gw={gw} maxWidth={maxWidth} onClose={onClose} t={DEFAULT_THEME} />

  const view = renderSync(hub(80), {
    patchConsole: false,
    stderr: new PassThrough() as unknown as NodeJS.WriteStream,
    stdin: Object.assign(new PassThrough(), { isTTY: false }) as unknown as NodeJS.ReadStream,
    stdout: stdout as unknown as NodeJS.WriteStream
  })

  const press = (ch: string, key: Record<string, boolean> = {}) => input.handlers.at(-1)!(ch, key)

  try {
    await vi.waitFor(() => expect(stripAnsi(output)).toContain('notes'))
    press('', { return: true })
    await vi.waitFor(() => expect(stripAnsi(output)).toContain('foo'))
    press('', { return: true })
    await vi.waitFor(() => expect(stripAnsi(output)).toContain('reinstall'))
    press('x')
    await vi.waitFor(() =>
      closes ? expect(onClose).toHaveBeenCalled() : expect(stripAnsi(output)).toContain('CAUTION')
    )
    expect(onClose).toHaveBeenCalledTimes(closes ? 1 : 0)

    if (!closes) {
      // The details asked for before the install arrive after it: both are on the screen that follows.
      answerInspect({ info: { description: 'late details', name: 'foo' } })
      await vi.waitFor(() => expect(stripAnsi(output)).toContain('late details'))
      output = ''
      view.rerender(hub(120))
      await vi.waitFor(() => expect(stripAnsi(output)).toContain('late details'))
      expect(stripAnsi(output)).toContain('CAUTION')
    }
  } finally {
    view.unmount()
    view.cleanup()
  }
})
