import { PassThrough } from 'stream'

import { renderSync } from '@hermes/ink'
import type { SessionInfo } from '@hermes/shared/gateway-types'
import React from 'react'
import { describe, expect, it } from 'vitest'

import { SessionPanel } from '../components/branding.js'
import { DEFAULT_THEME } from '../theme.js'

const delay = (ms: number) => new Promise(resolve => setTimeout(resolve, ms))

const makeStreams = (columns = 100) => {
  const stdout = new PassThrough()
  const stdin = new PassThrough()
  const stderr = new PassThrough()

  Object.assign(stdout, { columns, isTTY: false, rows: 40 })
  Object.assign(stdin, { isTTY: false })
  Object.assign(stderr, { isTTY: false })

  let captured = ''
  stdout.on('data', chunk => {
    captured += chunk.toString()
  })

  return { capture: () => captured, stderr, stdin, stdout }
}

const baseInfo = (over: Partial<SessionInfo> = {}): SessionInfo => ({
  mcp_servers: [],
  model: 'test-model',
  skills: { core: ['a'] },
  tools: { file: ['read_file'] },
  ...over
})

async function renderFooter(info: SessionInfo): Promise<string> {
  const streams = makeStreams()

  const instance = renderSync(React.createElement(SessionPanel, { info, sid: 'test', t: DEFAULT_THEME }), {
    patchConsole: false,
    stderr: streams.stderr as unknown as NodeJS.WriteStream,
    stdin: streams.stdin as unknown as NodeJS.ReadStream,
    stdout: streams.stdout as unknown as NodeJS.WriteStream
  })

  try {
    await delay(20)

    // eslint-disable-next-line no-control-regex
    return streams.capture().replace(/\u001b\[[0-9;]*m/g, '')
  } finally {
    instance.unmount()
    instance.cleanup()
  }
}

describe('branding optimization indicators', () => {
  it('renders no empty opt line when the gateway sends no indicator fields', async () => {
    const frame = await renderFooter(baseInfo())

    expect(frame).not.toContain('⚡ opt')
  })

  it('renders the opt line when an indicator is present', async () => {
    const frame = await renderFooter(baseInfo({ index_format: 'keywords' }))

    expect(frame).toContain('⚡ opt')
    expect(frame).toContain('keywords')
  })
})
