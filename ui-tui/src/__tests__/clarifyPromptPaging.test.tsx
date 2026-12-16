import { EventEmitter } from 'node:events'
import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import React from 'react'
import stripAnsi from 'strip-ansi'
import { describe, expect, it, vi } from 'vitest'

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

describe('ClarifyPrompt long questions', () => {
  it('keeps the choices on a short screen and pages the question with PgDn/PgUp', async () => {
    const question = [
      ...Array.from({ length: 30 }, (_, i) => `q${String(i + 1).padStart(2, '0')} detail`),
      'Which colour?'
    ].join('\n')
    const onQuestionAnswer = vi.fn()
    const stdin = new FakeInput()
    const stdout = Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 24 })
    const frames: string[] = []
    stdout.on('data', chunk => frames.push(chunk.toString()))

    const instance = renderSync(
      <ClarifyPrompt
        cols={80}
        onCancel={vi.fn()}
        onQuestionAnswer={onQuestionAnswer}
        req={{ questions: [{ choices: ['red', 'blue'], qid: 'q1', question }], requestId: 'r1' } as never}
        t={DEFAULT_THEME}
      />,
      {
        patchConsole: false,
        stdin: stdin as unknown as NodeJS.ReadStream,
        stdout: stdout as unknown as NodeJS.WriteStream
      }
    )

    await settle()
    const first = stripAnsi(frames.join(''))
    expect(first).toContain('1. red')
    expect(first).toContain('2. blue')
    expect(first).toContain('q01 detail')
    expect(first).not.toContain('Which colour?')
    expect(first).toMatch(/question lines 1–\d+ of 31 · PgUp\/PgDn to read the rest/)

    frames.length = 0
    stdin.send('\u001b[6~') // PgDn
    stdin.send('\u001b[6~')
    stdin.send('\u001b[6~')
    await settle()
    const last = stripAnsi(frames.join(''))
    expect(last).toContain('Which colour?')
    expect(last).not.toContain('q01 detail')

    frames.length = 0
    stdin.send('\u001b[5~') // PgUp
    stdin.send('\u001b[5~')
    stdin.send('\u001b[5~')
    await settle()
    expect(stripAnsi(frames.join(''))).toContain('q01 detail')

    stdin.send('2')
    await settle()
    expect(onQuestionAnswer).toHaveBeenCalledWith('q1', 'blue')

    instance.unmount()
    instance.cleanup()
  })
})
