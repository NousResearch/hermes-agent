import { PassThrough } from 'stream'

import { renderSync } from '@hermes/ink'
import type { SessionInfo } from '@hermes/shared/gateway-types'
import React from 'react'
import { describe, expect, it } from 'vitest'

import { SessionPanel } from '../components/branding.js'
import { DEFAULT_THEME } from '../theme.js'

// Invariant under test: the TUI banner shows the carried checkout's distance from upstream, which
// `hermes_cli/source_check.py::_resolve_channel` reports as `update_behind` even when a forward-only
// channel pin leaves the release target at the checkout's own HEAD.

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

const baseInfo = (update_behind: number, over: Partial<SessionInfo> = {}): SessionInfo => ({
  mcp_servers: [],
  model: 'test-model',
  skills: { core: ['a'] },
  tools: { file: ['read_file'] },
  update_behind,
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

describe('branding update-behind line', () => {
  it('renders the commit count for a carried checkout behind upstream', async () => {
    const frame = await renderFooter(baseInfo(275))

    expect(frame).toContain('275 commits behind')
    expect(frame).toContain('to update')
  })

  it('uses the singular for one commit', async () => {
    const frame = await renderFooter(baseInfo(1))

    expect(frame).toContain('1 commit behind')
  })

  it('renders up to date with the upstream commit when the checkout is current', async () => {
    const frame = await renderFooter(
      baseInfo(0, {
        update_upstream_date: '2026-12-04T04:14:00-05:00',
        update_upstream_sha: '13bed071c4aa'
      })
    )

    expect(frame).toContain('up to date')
    expect(frame).toContain('13bed071')
    expect(frame).toContain('2026-12-04 04:14')
  })

  it('renders a generic update-available notice when the count is unknown', async () => {
    const frame = await renderFooter(baseInfo(-1))

    expect(frame).toContain('update available')
    expect(frame).not.toContain('up to date')
  })
})

