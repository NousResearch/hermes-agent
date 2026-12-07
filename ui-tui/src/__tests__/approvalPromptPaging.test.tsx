import { EventEmitter } from 'node:events'
import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import React from 'react'
import stripAnsi from 'strip-ansi'
import { describe, expect, it, vi } from 'vitest'

import { ApprovalPrompt } from '../components/prompts.js'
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

describe('ApprovalPrompt long commands', () => {
  it('pages to every line of the command before a choice, and says where the rest is', async () => {
    const command = [...Array.from({ length: 10 }, (_, i) => `echo step ${i + 1}`), 'rm -rf ~/important'].join('\n')
    const onChoice = vi.fn()
    const stdin = new FakeInput()
    const stdout = Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 40 })
    const frames: string[] = []
    stdout.on('data', chunk => frames.push(chunk.toString()))

    const instance = renderSync(
      <ApprovalPrompt
        cols={80}
        onChoice={onChoice}
        onTell={vi.fn()}
        req={{ command, description: 'recursive delete', requestId: 'r1' }}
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
    expect(first).not.toContain('rm -rf ~/important')
    expect(first).toContain('lines 1–10 of 11 · press v to see the rest before choosing')
    expect(first).not.toContain('full text above')

    frames.length = 0
    stdin.send('v')
    await settle()
    const second = stripAnsi(frames.join(''))
    expect(second).toContain('rm -rf ~/important')
    expect(second).toContain('lines 11–11 of 11 (end)')
    expect(onChoice).not.toHaveBeenCalled()

    instance.unmount()
    instance.cleanup()
  })
})

describe('ApprovalPrompt schedule card', () => {
  const render = (req: Parameters<typeof ApprovalPrompt>[0]['req']) => {
    const stdin = new FakeInput()
    const stdout = Object.assign(new PassThrough(), { columns: 100, isTTY: false, rows: 40 })
    const frames: string[] = []
    stdout.on('data', chunk => frames.push(chunk.toString()))

    const instance = renderSync(
      <ApprovalPrompt cols={100} onChoice={vi.fn()} onTell={vi.fn()} req={req} t={DEFAULT_THEME} />,
      {
        patchConsole: false,
        stdin: stdin as unknown as NodeJS.ReadStream,
        stdout: stdout as unknown as NodeJS.WriteStream
      }
    )

    return { frames, instance }
  }

  it('shows the job description and schedule labels, never the synthetic command; commands keep their card', async () => {
    const req = {
      command: '<cronjob_manage> (schedule a new job)',
      description: 'Schedule "water" (every 2h, first run 10:00 AM PST): remind me to drink water',
      requestId: 'r1'
    }

    const schedule = render({ ...req, kind: 'schedule' })
    await settle()
    const card = stripAnsi(schedule.frames.join(''))
    expect(card).toContain('⏰ schedule this job?')
    expect(card).toContain('remind me to drink water')
    expect(card).not.toContain('<cronjob_manage>')
    expect(card).not.toContain('approval required')

    for (const label of ['1. Allow', '2. Allow for this chat', '3. Always allow new jobs', '4. Deny']) {
      expect(card).toContain(label)
    }

    schedule.instance.unmount()
    schedule.instance.cleanup()

    for (const kind of [undefined, 'something-new']) {
      const command = render({ ...req, kind })
      await settle()
      const plain = stripAnsi(command.frames.join(''))
      expect(plain).toContain('⚠ approval required')
      expect(plain).toContain('<cronjob_manage> (schedule a new job)')
      expect(plain).toContain('1. Allow once')
      command.instance.unmount()
      command.instance.cleanup()
    }
  })
})

describe('ApprovalPrompt batched schedule card', () => {
  const jobs = [
    { index: 1, name: 'water', summary: 'every 2h' },
    { index: 2, name: 'stretch', summary: 'daily 9:00' },
    { index: 3, name: 'report', summary: 'weekly' }
  ]

  const mount = (onChoice: (s: string, include?: number[]) => void) => {
    const stdin = new FakeInput()
    const stdout = Object.assign(new PassThrough(), { columns: 100, isTTY: false, rows: 40 })
    const frames: string[] = []
    stdout.on('data', chunk => frames.push(chunk.toString()))

    const instance = renderSync(
      <ApprovalPrompt
        cols={100}
        onChoice={onChoice}
        onTell={vi.fn()}
        req={{
          command: '<cronjob_manage>',
          description: '1. water\n2. stretch\n3. report',
          jobs,
          kind: 'schedule',
          requestId: 'r1'
        }}
        t={DEFAULT_THEME}
      />,
      {
        patchConsole: false,
        stdin: stdin as unknown as NodeJS.ReadStream,
        stdout: stdout as unknown as NodeJS.WriteStream
      }
    )

    return { frames, instance, stdin }
  }

  it('starts with every job checked, number keys toggle one, and the allow carries only the kept jobs', async () => {
    const onChoice = vi.fn()
    const { frames, instance, stdin } = mount(onChoice)
    await settle()
    const card = stripAnsi(frames.join(''))
    expect(card).toContain('⏰ schedule these jobs?')
    // The description above lists each job in full; a row names the job it toggles.
    expect(card).toContain('[x] 2. stretch')
    expect(card).toContain('3 of 3 jobs selected')

    stdin.send('2')
    await settle()
    expect(stripAnsi(frames.join(''))).toContain('[ ] 2. stretch')
    expect(onChoice).not.toHaveBeenCalled()

    stdin.send('\r')
    await settle()
    expect(onChoice).toHaveBeenCalledWith('once', [1, 3])
    instance.unmount()
    instance.cleanup()
  })

  it('answers Deny when every job was unchecked, since an empty include would keep them all', async () => {
    const onChoice = vi.fn()
    const { instance, stdin } = mount(onChoice)
    await settle()

    for (const key of ['1', '2', '3', '\r']) {
      stdin.send(key)
      await settle()
    }

    expect(onChoice).toHaveBeenCalledWith('deny')
    instance.unmount()
    instance.cleanup()
  })
})
