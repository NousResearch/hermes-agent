import { readFileSync } from 'node:fs'
import { PassThrough } from 'node:stream'

import { renderSync, Text } from '@hermes/ink'
import { isBangCommand } from '@hermes/shared/interpolation'
import React from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { armPendingRewind, sendPendingRewind } from '../app/backtrackStore.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { useSubmission } from '../app/useSubmission.js'

afterEach(resetUiState)

// tests/hermes_cli/test_bang_shell_mode.py reads the same corpus for the classic CLI.
const corpus = JSON.parse(
  readFileSync(new URL('../../../tests/fixtures/bang_command_corpus.json', import.meta.url), 'utf8')
) as { message: string[]; shell: string[]; shell_in_cli_only: string[] }

it('agrees with the classic CLI on which lines are shell commands', () => {
  expect(corpus.shell.filter(line => !isBangCommand(line))).toEqual([])
  expect([...corpus.message, ...corpus.shell_in_cli_only].filter(isBangCommand)).toEqual([])
})

it.each([
  { line: '!!! redo it', replaces: true },
  { line: '!echo hi', replaces: false }
])('an edit of an earlier message sent as $line replaces it: $replaces', ({ line, replaces }) => {
  const send = vi.fn()
  armPendingRewind({ send, sid: 's', target: {} as any })
  expect(sendPendingRewind({ display: line, text: line }, 's')).toBe(replaces)
  expect(send).toHaveBeenCalledTimes(replaces ? 1 : 0)
})

it.each([
  { line: '!!! that is wrong, redo it', method: 'prompt.submit' },
  { line: '  ![x](y.png) what is this', method: 'prompt.submit' },
  { line: '! echo hi', method: 'shell.exec' }
])('sends $line to $method, typed or queued', ({ line, method }) => {
  patchUiState({ info: { model: 'test', stored_session_id: 's', skills: {}, tools: {} } as any, sid: 's' })
  const request = vi.fn((_method: string, _params: Record<string, unknown>) => new Promise(() => {}))
  let submission!: ReturnType<typeof useSubmission>

  function Harness() {
    submission = useSubmission({
      appendMessage: vi.fn(),
      composerActions: { clearIn: vi.fn(), pushHistory: vi.fn() } as any,
      composerRefs: { queueEditRef: { current: null }, queueRef: { current: [] }, tokensRef: { current: [] } } as any,
      composerState: { completions: [], input: '', inputBuf: [], queuedDisplay: [] } as any,
      gw: { isCanonical: true, request } as any,
      setLastUserMsg: vi.fn(),
      slashRef: { current: () => true },
      submitRef: { current: () => {} },
      sys: vi.fn()
    })

    return <Text>ready</Text>
  }

  const instance = renderSync(<Harness />, {
    patchConsole: false,
    stderr: new PassThrough() as any,
    stdin: new PassThrough() as any,
    stdout: Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 20 }) as any
  })

  try {
    submission.dispatchSubmission(line)
    patchUiState({ busy: false })
    submission.sendQueued(line)
    expect(request.mock.calls.map(([name]) => name)).toEqual([method, method])
    expect(request.mock.calls[0]![1]).toMatchObject(method === 'shell.exec' ? { command: 'echo hi' } : { text: line.trim() })
  } finally {
    instance.unmount()
  }
})
