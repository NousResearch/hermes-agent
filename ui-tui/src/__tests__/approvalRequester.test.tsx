import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import React from 'react'
import stripAnsi from 'strip-ansi'
import { expect, it, vi } from 'vitest'

import { ApprovalPrompt } from '../components/prompts.js'
import { approvalRequester } from '../lib/approvalJobs.js'
import { DEFAULT_THEME } from '../theme.js'

// A subagent's name is model-written text beside a command the user is about to allow: it takes exactly
// one row, above the command, and the main agent's prompt has no such row.
function frame(raw: Record<string, unknown>): string[] {
  const stdout = Object.assign(new PassThrough(), { columns: 60, isTTY: false, rows: 30 })
  const stdin = Object.assign(new PassThrough(), { isTTY: false, ref() {}, setRawMode() {}, unref() {} })
  let output = ''
  stdout.on('data', chunk => (output += chunk.toString()))

  const instance = renderSync(
    <ApprovalPrompt
      cols={60}
      onChoice={vi.fn()}
      onTell={vi.fn()}
      req={{ command: 'rm -rf build', description: 'recursive delete', requestId: 'r1', ...approvalRequester(raw) }}
      t={DEFAULT_THEME}
    />,
    { patchConsole: false, stdin: stdin as never, stdout: stdout as never }
  )

  instance.unmount()
  instance.cleanup()

  return stripAnsi(output).split('\n')
}

it('names the subagent on one row above the command, and adds nothing for the main agent', () => {
  const main = frame({})
  const child = frame({ requested_by: `Audit files ${'x'.repeat(68)}`, requested_by_more: 1 })
  const at = child.findIndex(line => line.includes('Asked by subagent: Audit files'))

  expect(at).toBeGreaterThan(0)
  expect(child[at + 1]).toContain('rm -rf build')
  expect(child.toSpliced(at, 1)).toEqual(main)
  expect(frame({ requested_by: 'Audit files', requested_by_more: 1 }).join('\n')).toContain('Audit files (+1 more)')
})
