import { EventEmitter } from 'node:events'
import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import React from 'react'
import stripAnsi from 'strip-ansi'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { createServerRequestHandler } from '../app/createServerRequestHandler.js'
import { getOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { SecretPrompt } from '../components/maskedPrompt.js'
import { DEFAULT_THEME } from '../theme.js'

class FakeInput extends EventEmitter {
  chunks: string[] = []
  isRaw = false
  isTTY = true
  readableLength = 0

  read() {
    const next = this.chunks.shift() ?? null
    this.readableLength = this.chunks.length

    return next
  }

  ref = vi.fn()

  send(...chunks: string[]) {
    this.chunks.push(...chunks)
    this.readableLength = this.chunks.length
    this.emit('readable')
  }

  setEncoding = vi.fn()

  setRawMode = vi.fn((enabled: boolean) => {
    this.isRaw = enabled
  })

  unref = vi.fn()
}

const COLS = 200
const settle = (ms = 25) => new Promise(resolve => setTimeout(resolve, ms))

function mount(node: React.ReactElement) {
  const stdin = new FakeInput()
  const stdout = Object.assign(new PassThrough(), { columns: COLS, isTTY: false, rows: 24 })
  const frames: string[] = []
  stdout.on('data', chunk => frames.push(chunk.toString()))

  const instance = renderSync(node, {
    patchConsole: false,
    stdin: stdin as unknown as NodeJS.ReadStream,
    stdout: stdout as unknown as NodeJS.WriteStream
  })

  return { frames, instance, stdin }
}

const screenText = (frames: string[]) => stripAnsi(frames.join(''))

afterEach(() => {
  resetOverlayState()
})

describe('secret server request', () => {
  it('keeps delivery and target_label for a Portal intake', () => {
    createServerRequestHandler({ ringPromptBell: vi.fn(), setStatus: vi.fn() })({
      fail: vi.fn(),
      id: 'secret-portal',
      method: 'secret',
      params: {
        delivery: 'portal_intake',
        env_var: 'OPENAI_API_KEY',
        prompt: 'Model access',
        target_label: 'Portal Secrets Plane (portal.nousresearch.com)'
      },
      respond: vi.fn()
    })

    expect(getOverlayState().secret).toEqual({
      delivery: 'portal_intake',
      envVar: 'OPENAI_API_KEY',
      prompt: 'Model access',
      requestId: 'secret-portal',
      targetLabel: 'Portal Secrets Plane (portal.nousresearch.com)'
    })
  })

  it('keeps the local .env shape when the gateway names no delivery', () => {
    createServerRequestHandler({ ringPromptBell: vi.fn(), setStatus: vi.fn() })({
      fail: vi.fn(),
      id: 'secret-local',
      method: 'secret',
      params: { env_var: 'TEST_SECRET', prompt: 'Paste a secret' },
      respond: vi.fn()
    })

    expect(getOverlayState().secret).toEqual({
      envVar: 'TEST_SECRET',
      prompt: 'Paste a secret',
      requestId: 'secret-local'
    })
  })
})

describe('SecretPrompt', () => {
  it('names the Portal Secrets Plane destination and its privacy terms for portal_intake', async () => {
    const onSubmit = vi.fn()

    const { frames, instance, stdin } = mount(
      <SecretPrompt
        cols={COLS}
        delivery="portal_intake"
        envVar="OPENAI_API_KEY"
        onSubmit={onSubmit}
        prompt="Model access"
        t={DEFAULT_THEME}
        targetLabel="Portal Secrets Plane (portal.nousresearch.com)"
      />
    )

    await settle()
    stdin.send('sk-test')
    await settle()
    stdin.send('\r')
    await settle()

    const screen = screenText(frames)

    expect(screen).toContain('Model access')
    expect(screen).toContain('for OPENAI_API_KEY → Portal Secrets Plane (portal.nousresearch.com)')
    expect(screen).toContain('write-only · never written to .env · never shown to the agent')
    expect(screen).not.toContain('sk-test')
    expect(onSubmit).toHaveBeenCalledWith('sk-test')

    instance.unmount()
    instance.cleanup()
  })

  it('keeps the plain env-var hint for a local .env secret', async () => {
    const { frames, instance } = mount(
      <SecretPrompt cols={COLS} envVar="TEST_SECRET" onSubmit={vi.fn()} prompt="Paste a secret" t={DEFAULT_THEME} />
    )

    await settle()

    const screen = screenText(frames)

    expect(screen).toContain('for TEST_SECRET')
    expect(screen).not.toContain('Portal Secrets Plane')

    instance.unmount()
    instance.cleanup()
  })
})
