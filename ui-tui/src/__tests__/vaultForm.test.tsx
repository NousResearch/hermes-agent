import { EventEmitter } from 'node:events'
import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import React from 'react'
import stripAnsi from 'strip-ansi'
import { describe, expect, it, vi } from 'vitest'

import { GatewayProvider } from '../app/gatewayContext.js'
import { $overlayState, resetOverlayState } from '../app/overlayStore.js'
import { vaultCommand } from '../app/slash/commands/vault.js'
import { buildLoginSecret, isValidOrigin, validateLoginForm, VaultForm } from '../components/vaultForm.js'
import type { GatewayClient } from '../gatewayClient.js'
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

describe('vault form validation', () => {
  it('accepts a complete login and treats the authenticator key as optional', () => {
    const values = {
      label: 'GitHub work',
      origin: 'https://github.com',
      identifierType: 'email' as const,
      identifier: ' me@example.com ',
      password: 's3cret',
      otp: ''
    }

    expect(validateLoginForm(values)).toEqual({})
    expect(buildLoginSecret(values)).toEqual({
      identifier_type: 'email',
      identifier: 'me@example.com',
      password: 's3cret'
    })
  })

  it('includes the authenticator key when one is given', () => {
    const secret = buildLoginSecret({
      label: 'x',
      origin: 'https://example.com',
      identifierType: 'username',
      identifier: 'someone',
      password: 'pw',
      otp: 'JBSWY3DPEHPK3PXP'
    })

    expect(secret.otp_secret).toBe('JBSWY3DPEHPK3PXP')
  })

  it('requires a label, an http(s) origin, an identifier and a password', () => {
    expect(
      validateLoginForm({
        label: '',
        origin: 'github.com',
        identifierType: 'email',
        identifier: '',
        password: '',
        otp: ''
      })
    ).toEqual({ label: true, origin: true, identifier: true, password: true })

    expect(
      validateLoginForm({
        label: 'Label',
        origin: 'ftp://example.com',
        identifierType: 'email',
        identifier: 'a@b.c',
        password: 'pw',
        otp: ''
      }).origin
    ).toBe(true)
  })

  it('accepts http origins with a host', () => {
    expect(isValidOrigin('http://localhost:3000')).toBe(true)
    expect(isValidOrigin('https://example.com/path')).toBe(true)
    expect(isValidOrigin('https://')).toBe(false)
    expect(isValidOrigin('')).toBe(false)
  })
})

describe('vault command', () => {
  const ctx = (sys = vi.fn()) => ({ transcript: { sys } }) as never

  it('opens the form for /vault add', () => {
    resetOverlayState()
    vaultCommand.run('add', ctx(), '/vault add')

    expect($overlayState.get().vaultForm).toBe(true)
  })

  it('prints usage and opens nothing for an unknown subcommand', () => {
    resetOverlayState()
    const sys = vi.fn()
    vaultCommand.run('bogus', ctx(sys), '/vault bogus')

    expect(sys).toHaveBeenCalled()
    expect($overlayState.get().vaultForm).toBe(false)
  })
})

describe('VaultForm', () => {
  const setup = () => {
    const request = vi.fn().mockResolvedValue({ id: 'vh_1' })
    const stdin = new FakeInput()
    const stdout = Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 40 })
    const frames: string[] = []
    stdout.on('data', chunk => frames.push(chunk.toString()))

    const instance = renderSync(
      <GatewayProvider value={{ gw: { request } as unknown as GatewayClient, rpc: {} as never }}>
        <VaultForm cols={80} t={DEFAULT_THEME} />
      </GatewayProvider>,
      {
        patchConsole: false,
        stdin: stdin as unknown as NodeJS.ReadStream,
        stdout: stdout as unknown as NodeJS.WriteStream
      }
    )

    return { stdin, frames, request, instance }
  }

  const type = async (stdin: FakeInput, text: string) => {
    stdin.send(text)
    await settle()
  }

  const press = async (stdin: FakeInput, key: string) => {
    stdin.send(key)
    await settle()
  }

  it('saves a filled login through vault.add without echoing the password', async () => {
    const { stdin, frames, request, instance } = setup()

    await type(stdin, 'GitHub work')
    await press(stdin, '\r')
    await type(stdin, 'https://github.com')
    await press(stdin, '\r')
    await press(stdin, '\t')
    await type(stdin, 'me@example.com')
    await press(stdin, '\r')
    await type(stdin, 's3cret')
    await press(stdin, '\r')
    await settle(200)

    const text = stripAnsi(frames.join(''))
    expect(text).toContain('Saved login · vh_1')
    expect(text).not.toContain('s3cret')
    expect(request).toHaveBeenCalledWith(
      'vault.add',
      expect.objectContaining({
        kind: 'login',
        label: 'GitHub work',
        origin: 'https://github.com',
        secret: { identifier_type: 'email', identifier: 'me@example.com', password: 's3cret' }
      })
    )

    instance.unmount()
    instance.cleanup()
  })

  it('shows a validation error and writes nothing when required fields are empty', async () => {
    const { stdin, frames, request, instance } = setup()

    await press(stdin, '\r') // label → origin
    await press(stdin, '\r') // origin → identifier type
    await press(stdin, '\t') // identifier
    await press(stdin, '\r') // password
    await press(stdin, '\r') // submit
    await settle(100)

    const text = stripAnsi(frames.join(''))
    expect(text).toContain('Fix the highlighted fields.')
    expect(request).not.toHaveBeenCalled()

    instance.unmount()
    instance.cleanup()
  })
})
