import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import React from 'react'
import stripAnsi from 'strip-ansi'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { ConfirmPrompt } from '../components/prompts.js'
import { DEFAULT_THEME } from '../theme.js'
import type { ConfirmReq } from '../types.js'

class FakeInput extends PassThrough {
  isTTY = true
  ref = vi.fn()
  setRawMode = vi.fn()
  unref = vi.fn()
}

afterEach(() => {
  vi.useRealTimers()
})

async function mount(req: Partial<ConfirmReq>) {
  const stdin = new FakeInput()
  const stdout = Object.assign(new PassThrough(), { columns: 60, isTTY: false, rows: 24 })
  const frames: string[] = []
  stdout.on('data', chunk => frames.push(chunk.toString()))
  const pressed: string[] = []

  const prompt = (asked: Partial<ConfirmReq>) => (
    <ConfirmPrompt
      onCancel={() => pressed.push('cancel')}
      onConfirm={() => pressed.push('confirm')}
      onDismiss={() => pressed.push('dismiss')}
      req={{ onConfirm: () => undefined, title: 'Sure?', ...asked }}
      t={DEFAULT_THEME}
    />
  )

  const instance = renderSync(prompt(req), {
    exitOnCtrlC: false,
    patchConsole: false,
    // SAFETY: the parts of a terminal Ink uses.
    stdin: stdin as unknown as NodeJS.ReadStream,
    stdout: stdout as unknown as NodeJS.WriteStream
  })

  const tick = async () => {
    await vi.advanceTimersByTimeAsync(80)
  }

  await tick()

  return {
    cleanup() {
      instance.unmount()
      instance.cleanup()
    },
    pressed,
    async rerender(next: Partial<ConfirmReq>) {
      instance.rerender(prompt(next))
      await tick()
    },
    async send(keys: string) {
      stdin.write(keys)
      await tick()
    },
    text: () => stripAnsi(frames.join(''))
  }
}

describe('ConfirmPrompt', () => {
  it('defaults to safe/link action and separates decline (n) from dismiss (Ctrl+C / Esc)', async () => {
    vi.useFakeTimers()
    const ui = await mount({ opensPage: true })
    await ui.send('\r')
    await ui.send('n')
    await ui.send('\x03')
    await ui.send('\x1b')
    await ui.rerender({ danger: true })
    await ui.send('\r')
    expect(ui.pressed).toEqual(['confirm', 'cancel', 'dismiss', 'dismiss', 'cancel'])
    ui.cleanup()
  })

  it('draws an access request as one compact box with the whole reason and its page first', async () => {
    vi.useFakeTimers()

    const ui = await mount({
      cancelLabel: 'Not now',
      confirmLabel: 'Review in Nous Portal',
      detail: '“To find the invoice from Acme that you asked about yesterday”',
      opensPage: true,
      title: 'Gmail access · Read'
    })

    expect(ui.text().trimEnd().split(/\r?\n/).map(line => line.trimEnd())).toEqual([
      '╭──────────────────────────────────────────────────────╮',
      '│ Gmail access · Read                                  │',
      '│ “To find the invoice from Acme that you asked about  │',
      '│ yesterday”                                           │',
      '│                                                      │',
      '│ ▸ Review in Nous Portal                              │',
      '│   Not now                                            │',
      '│ ↑↓ select · Enter · Esc close                        │',
      '╰──────────────────────────────────────────────────────╯'
    ])
    ui.cleanup()
  })
})
