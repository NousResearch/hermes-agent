import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import React from 'react'
import stripAnsi from 'strip-ansi'
import { describe, expect, it, vi } from 'vitest'

import { ConfirmPrompt } from '../components/prompts.js'
import { DEFAULT_THEME } from '../theme.js'
import type { ConfirmReq } from '../types.js'

class FakeInput extends PassThrough {
  isTTY = true
  ref = vi.fn()
  setRawMode = vi.fn()
  unref = vi.fn()
}

// Ink holds a lone Escape back until it knows that no arrow key follows.
const settle = () => new Promise(resolve => setTimeout(resolve, 80))
const LINK = `https://portal.nousresearch.com/grants/${'0123456789'.repeat(9)}`

async function press(keys: string, req: Partial<ConfirmReq>, replacedBy?: Partial<ConfirmReq>) {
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

  await settle()

  if (replacedBy) {
    instance.rerender(prompt(replacedBy))
    await settle()
  }

  const text = stripAnsi(frames.join(''))
  stdin.write(keys)
  await settle()
  instance.unmount()
  instance.cleanup()

  return { pressed, text }
}

describe('ConfirmPrompt', () => {
  it('starts on the safe answer, and on the page when there is one to open', async () => {
    expect((await press('\r', {})).pressed).toEqual(['cancel'])
    expect((await press('\r', { danger: true })).pressed).toEqual(['cancel'])
    expect((await press('\r', { link: LINK })).pressed).toEqual(['confirm'])
  })

  it.each([
    ['n', 'cancel'],
    ['\x03', 'dismiss'],
    ['\x1b', 'dismiss']
  ])('tells a no from closing the prompt (%j)', async (key, meaning) => {
    expect((await press(key, { link: LINK })).pressed).toEqual([meaning])
  })

  it.each([
    ['a page, then a dangerous question', { link: LINK }, { danger: true }, 'cancel'],
    ['a question, then a page', {}, { link: LINK }, 'confirm']
  ])('starts afresh when another question takes its place: %s', async (_when, first, second, meaning) => {
    expect((await press('\r', first, second)).pressed).toEqual([meaning])
  })

  it('shows a link longer than the terminal whole, to copy it over SSH', async () => {
    const { text } = await press('', { detail: 'Access: Read', link: LINK })

    expect(text.replace(/[\s║]/g, '')).toContain(LINK)
  })
})
