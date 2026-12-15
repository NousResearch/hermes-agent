import { EventEmitter } from 'node:events'
import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import React from 'react'
import stripAnsi from 'strip-ansi'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $connectionOperation } from '../app/connectionOperationStore.js'
import { GatewayProvider } from '../app/gatewayContext.js'
import { $uiState } from '../app/uiStore.js'
import { ConnectionSetupOverlay } from '../components/connectionSetupOverlay.js'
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

afterEach(() => {
  $connectionOperation.set(null)
  $uiState.set({ ...$uiState.get(), sid: null })
})

describe('ConnectionSetupOverlay MCP launch details and verbs', () => {
  it('shows Update copy, caps long launch lines to keep controls visible on 80x24, and pages on PgDn', async () => {
    const longTarget = `npx -y @acme/mcp ${Array.from({ length: 18 }, (_, i) => `--flag-${i}=val${i}`).join(' ')}`
    $uiState.set({ ...$uiState.get(), sid: 's1' })
    $connectionOperation.set({
      deadlineAt: Date.now() / 1000 + 300,
      opId: 'op-1',
      seq: 1,
      targets: [
        {
          action: 'install',
          kind: 'mcp',
          launch: {
            kind: 'stdio',
            previous_target: 'npx -y @acme/old-mcp',
            target: longTarget
          },
          name: 'demo',
          state: 'pending',
          update: true
        }
      ],
      toolCallId: 'call-1'
    })

    const stdin = new FakeInput()
    const stdout = Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 24 })
    const frames: string[] = []
    stdout.on('data', chunk => frames.push(chunk.toString()))

    const gw = { request: vi.fn().mockResolvedValue({ status: 'ok' }) } as never
    const instance = renderSync(
      <GatewayProvider value={{ gw } as never}>
        <ConnectionSetupOverlay cols={80} t={DEFAULT_THEME} />
      </GatewayProvider>,
      {
        patchConsole: false,
        stdin: stdin as unknown as NodeJS.ReadStream,
        stdout: stdout as unknown as NodeJS.WriteStream
      }
    )

    try {
      await settle()
      const first = stripAnsi(frames.join(''))
      expect(first).toContain('Update demo')
      expect(first).toContain('Runs: npx -y @acme/mcp')
      expect(first).toContain('PgUp/PgDn')
      expect(first).toContain('▸ Update')
      expect(first).toContain('Skip')

      frames.length = 0
      stdin.send('\x1b[6~')
      await settle()
      const next = stripAnsi(frames.join(''))
      expect(next).toContain('Previously: npx -y @acme/old-mcp')
      expect(next).toContain('▸ Update')
    } finally {
      instance.unmount()
      instance.cleanup()
    }
  })
})
