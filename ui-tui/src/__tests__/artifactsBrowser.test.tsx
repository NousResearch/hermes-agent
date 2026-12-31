import { EventEmitter } from 'node:events'
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import React from 'react'
import stripAnsi from 'strip-ansi'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { ArtifactsBrowser } from '../components/artifactsBrowser.js'
import { parseArtifact } from '../lib/artifacts.js'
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

const settle = (ms = 30) => new Promise(resolve => setTimeout(resolve, ms))
const dirs: string[] = []

afterEach(() => {
  for (const dir of dirs.splice(0)) {
    rmSync(dir, { force: true, recursive: true })
  }
})

const LONG_PLAN = [
  '# Ship the exporter',
  ...Array.from({ length: 40 }, (_, i) => `intro line ${i}`),
  '## Tasks',
  '```mermaid',
  'graph TD; A-->B',
  '```',
  '```sh',
  '# not a heading',
  '```',
  '### Task 3: wire the CLI flag',
  'step: add --format to the parser \x1b_Gf=100;AAAA\x1b\\ \x1b]1337;File=inline=1:AAAA\x07done',
  // Few lines after the last heading: jumping there must still put it at the top.
  ...Array.from({ length: 3 }, (_, i) => `detail ${i}`)
].join('\n')

function mount(cwd: string) {
  const stdin = new FakeInput()
  const stdout = Object.assign(new PassThrough(), { columns: 90, isTTY: false, rows: 24 })
  const raw: string[] = []
  stdout.on('data', chunk => raw.push(chunk.toString()))
  const onClose = vi.fn()

  const instance = renderSync(<ArtifactsBrowser cwd={cwd} onClose={onClose} t={DEFAULT_THEME} />, {
    patchConsole: false,
    stdin: stdin as unknown as NodeJS.ReadStream,
    stdout: stdout as unknown as NodeJS.WriteStream
  })

  const frame = () => {
    const text = raw.join('')
    raw.length = 0

    return text
  }

  return { frame, instance, onClose, stdin }
}

function workspace(plans: Record<string, string>) {
  const cwd = mkdtempSync(join(tmpdir(), 'artifacts-'))
  dirs.push(cwd)
  mkdirSync(join(cwd, '.hermes', 'plans'), { recursive: true })

  for (const [name, body] of Object.entries(plans)) {
    writeFileSync(join(cwd, '.hermes', 'plans', name), body)
  }

  return cwd
}

describe('saved-plan browser', () => {
  it('outlines headings outside code fences and labels diagram fences as text', () => {
    const doc = parseArtifact(LONG_PLAN, lang => `[${lang} as text]`)

    expect(doc.headings.map(h => [h.level, h.title])).toEqual([
      [1, 'Ship the exporter'],
      [2, 'Tasks'],
      [3, 'Task 3: wire the CLI flag']
    ])
    expect(doc.lines).toContain('[mermaid as text]')
    expect(doc.lines.join('\n')).not.toContain('\x1b')
  })

  it('jumps to a nested heading in a long plan, backs out with Esc, and never writes the file', async () => {
    const cwd = workspace({ '2026-12-17_101500-exporter.md': LONG_PLAN })
    const path = join(cwd, '.hermes', 'plans', '2026-12-17_101500-exporter.md')
    const { frame, instance, onClose, stdin } = mount(cwd)

    try {
      await settle()
      expect(stripAnsi(frame())).toContain('2026-12-17_101500-exporter.md')

      stdin.send('\r')
      await settle()
      expect(stripAnsi(frame())).toContain('Task 3: wire the CLI flag')

      stdin.send('\x1b[B')
      await settle()
      stdin.send('\x1b[B')
      await settle()
      frame()
      stdin.send('\r')
      await settle()
      const reading = frame()
      const text = stripAnsi(reading)
      expect(text).toContain('### Task 3: wire the CLI flag')
      expect(text).toContain(`line ${LONG_PLAN.split('\n').indexOf('### Task 3: wire the CLI flag') + 2}/`)
      expect(text).toContain('step: add --format to the parser')
      expect(text).not.toContain('intro line 0')
      // The file's own graphics escapes never reach the terminal.
      expect(reading).not.toContain('\x1b_G')
      expect(reading).not.toContain('1337;File')

      // A lone Esc resolves after the escape-sequence timeout: back to the outline, not closed.
      stdin.send('\x1b')
      await settle(250)
      expect(stripAnsi(frame())).toContain('Enter jump')
      expect(onClose).not.toHaveBeenCalled()

      stdin.send('q')
      await settle()
      expect(onClose).toHaveBeenCalledOnce()
      expect(readFileSync(path, 'utf8')).toBe(LONG_PLAN)
    } finally {
      instance.unmount()
      instance.cleanup()
    }
  })

  it('reports a plan deleted after listing and refreshes the list instead of crashing', async () => {
    const cwd = workspace({ 'gone.md': '# Gone\n' })
    const { frame, instance, stdin } = mount(cwd)

    try {
      await settle()
      expect(stripAnsi(frame())).toContain('gone.md')
      rmSync(join(cwd, '.hermes', 'plans', 'gone.md'))

      stdin.send('\r')
      await settle()
      const text = stripAnsi(frame())
      expect(text).toContain('gone.md is no longer on disk')
      expect(text).toContain('No saved plans in this workspace yet')
    } finally {
      instance.unmount()
      instance.cleanup()
    }
  })
})
