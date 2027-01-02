import { PassThrough } from 'stream'

import { renderSync } from '@hermes/ink'
import type { SessionInfo } from '@hermes/shared/gateway-types'
import React from 'react'
import { expect, it } from 'vitest'

import { UpdateNotice } from '../components/branding.js'
import { DEFAULT_THEME } from '../theme.js'

async function noticeText(update: Partial<SessionInfo>): Promise<string> {
  const stream = (over = {}) => Object.assign(new PassThrough(), { columns: 120, isTTY: false, rows: 40, ...over })
  const stdout = stream()
  let output = ''
  stdout.on('data', chunk => (output += chunk.toString()))

  const instance = renderSync(
    React.createElement(UpdateNotice, { info: { skills: {}, tools: {}, ...update } as SessionInfo, t: DEFAULT_THEME }),
    {
      patchConsole: false,
      stderr: stream() as unknown as NodeJS.WriteStream,
      stdin: stream() as unknown as NodeJS.ReadStream,
      stdout: stdout as unknown as NodeJS.WriteStream
    }
  )

  await new Promise(resolve => setTimeout(resolve, 20))
  instance.unmount()

  // eslint-disable-next-line no-control-regex
  return output.replace(/\x1b\[[0-9;?]*[ -/]*[@-~]/g, ' ').replace(/\s+/g, ' ')
}

it('names the configured repository and branch beside the commit count', async () => {
  expect(await noticeText({ update_behind: 3, update_source: 'someone/fork@dev-test' })).toContain(
    '3 commits behind someone/fork@dev-test'
  )
})

it('stays unnamed on the default source and silent when up to date', async () => {
  const unnamed = await noticeText({ update_behind: 1 })
  expect(unnamed).toContain('1 commit behind')
  expect(unnamed).not.toContain('@')
  expect(await noticeText({ update_behind: 0, update_source: 'someone/fork@dev-test' })).not.toContain('behind')
})
