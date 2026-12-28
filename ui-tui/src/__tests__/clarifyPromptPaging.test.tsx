import { EventEmitter } from 'node:events'
import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import React from 'react'
import stripAnsi from 'strip-ansi'
import { describe, expect, it, vi } from 'vitest'

import { $clarifyPages } from '../app/overlayStore.js'
import { ClarifyPrompt } from '../components/prompts.js'
import { DEFAULT_THEME } from '../theme.js'

class FakeInput extends EventEmitter {
  chunks: string[] = []
  isRaw = false
  isTTY = true
  readableLength = 0
  ref = vi.fn()
  setEncoding = vi.fn()
  unref = vi.fn()

  read() {
    const next = this.chunks.shift() ?? null
    this.readableLength = this.chunks.length

    return next
  }

  send(chunk: string) {
    this.chunks.push(chunk)
    this.readableLength = this.chunks.length
    this.emit('readable')
  }

  setRawMode = vi.fn((enabled: boolean) => {
    this.isRaw = enabled
  })
}

const settle = (ms = 25) => new Promise(resolve => setTimeout(resolve, ms))

const renderClarify = (question: string, choices: string[], rows = 24) => {
  const onQuestionAnswer = vi.fn()
  const stdin = new FakeInput()
  const stdout = Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows })
  const frames: string[] = []
  stdout.on('data', chunk => frames.push(chunk.toString()))

  const instance = renderSync(
    <ClarifyPrompt
      cols={80}
      onCancel={vi.fn()}
      onQuestionAnswer={onQuestionAnswer}
      req={{ questions: [{ choices, qid: 'q1', question }], requestId: 'r1' } as never}
      t={DEFAULT_THEME}
    />,
    {
      patchConsole: false,
      stdin: stdin as unknown as NodeJS.ReadStream,
      stdout: stdout as unknown as NodeJS.WriteStream
    }
  )

  const take = () => {
    const text = stripAnsi(frames.join(''))
    frames.length = 0

    return text
  }

  return { instance, onQuestionAnswer, stdin, take }
}

const LONG_QUESTION = [
  ...Array.from({ length: 30 }, (_, i) => `q${String(i + 1).padStart(2, '0')} detail`),
  'Which colour?'
].join('\n')

describe('ClarifyPrompt long questions', () => {
  it('keeps the choices on a short screen and pages the question with Alt+PgDn/PgUp and v', async () => {
    const { instance, onQuestionAnswer, stdin, take } = renderClarify(LONG_QUESTION, ['red', 'blue'])

    await settle()
    const first = take()
    expect(first).toContain('1. red')
    expect(first).toContain('2. blue')
    expect(first).toContain('q01 detail')
    expect(first).not.toContain('Which colour?')
    expect(first).toMatch(/question lines 1–\d+ of 31 · v \/ Alt\+PgDn for the rest/)

    // Plain PgDn belongs to the transcript behind the prompt, not the question.
    stdin.send('\u001b[6~')
    await settle()
    expect(take()).not.toContain('Which colour?')

    for (let i = 0; i < 4; i++) {
      stdin.send('\u001b[6;3~') // Alt+PgDn, clamped at the last page
    }

    await settle()
    const last = take()
    expect(last).toContain('Which colour?')
    expect(last).not.toContain('q01 detail')

    stdin.send('\u001b[5;3~') // Alt+PgUp moves back one page from the last
    await settle()
    expect(take()).not.toContain('Which colour?')

    stdin.send('v') // v steps forward to the last page...
    stdin.send('v') // ...and wraps back to the top

    await settle()
    expect(take()).toContain('q01 detail')

    stdin.send('2')
    await settle()
    expect(onQuestionAnswer).toHaveBeenCalledWith('q1', 'blue')

    instance.unmount()
    instance.cleanup()
  })

  it('sizes the question page around choices that wrap, so the whole panel fits the terminal', async () => {
    const longChoice = (tag: string) => `${tag} ${'with a long explanation of the trade-off '.repeat(4)}`
    const { instance, take } = renderClarify(LONG_QUESTION, [longChoice('alpha'), longChoice('beta')])

    await settle()
    const frame = take()
    const rows = frame.split('\n').filter(line => line.trim()).length
    expect(frame).toContain('3. Other')
    // 24 terminal rows minus the composer/status rows the panel shares the screen with.
    expect(rows).toBeLessThanOrEqual(24 - 7)

    instance.unmount()
    instance.cleanup()
  })

  it('offers only Alt+PgDn on an open-ended question, where v is a letter of the answer', async () => {
    const { instance, onQuestionAnswer, stdin, take } = renderClarify(LONG_QUESTION, [])

    await settle()
    const first = take()
    const end = Number(first.match(/question lines 1–(\d+) of 31 · Alt\+PgDn for the rest/)?.[1])
    expect(end).toBeGreaterThan(0)

    // Paging does not start the answer, so no line is skipped.
    stdin.send('\u001b[6;3~')
    await settle()
    expect(take()).toContain(`q${String(end + 1).padStart(2, '0')} detail`)

    stdin.send('v')
    await settle()
    stdin.send('\r')
    await settle()
    expect(onQuestionAnswer).toHaveBeenCalledWith('q1', expect.stringContaining('v'))

    instance.unmount()
    instance.cleanup()
  })

  it('claims Alt+PgUp/PgDn only while the question on screen has pages', async () => {
    const short = renderClarify('Which colour?', ['red', 'blue'])
    await settle()
    expect($clarifyPages.get()).toBe(1)
    short.instance.unmount()
    short.instance.cleanup()

    const long = renderClarify(LONG_QUESTION, ['red', 'blue'])
    await settle()
    expect($clarifyPages.get()).toBeGreaterThan(1)
    long.instance.unmount()
    long.instance.cleanup()
    expect($clarifyPages.get()).toBe(1)
  })
})
