import { describe, expect, it } from 'vitest'

import type { SessionInfo, SessionMessage } from '@/types/hermes'

import { collectArtifactsForSession } from './artifact-utils'
import { codeRunResult, declarationStdout } from './code-run-test-utils'

const day = (n: number) => 1_781_000_000 + n * 86_400

const session = { id: 'run', profile: 'work', title: 'Briefing' } as SessionInfo

const run = (n: number, content: string, tool_name = 'execute_code') =>
  ({ role: 'tool', tool_name, content, timestamp: day(n) }) as unknown as SessionMessage

const reportOf = (messages: SessionMessage[], value: string) =>
  collectArtifactsForSession(session, messages, 'latest').find(record => record.value === value)?.report

describe('execute_code report declarations', () => {
  it("reads a declaration only from a run's whole stdout, and a failed run fails it", () => {
    const b = declarationStdout('/r/brief-2.md', { series: 'Morning brief', supersedes: '/r/brief-1.md' })

    expect(reportOf([run(2, codeRunResult(b))], '/r/brief-2.md')).toEqual({
      series: 'Morning brief',
      supersedes: '/r/brief-1.md',
      declaredAt: day(2) * 1000
    })

    // The run raised after printing: the tool reports `error` with the traceback after the stdout.
    // Its status wins over a declaration that says nothing of failure.
    const rewrite = declarationStdout('/r/brief-2.md', { series: 'Morning brief', status: 'ok' })

    expect(reportOf([run(3, codeRunResult(rewrite, 'error'))], '/r/brief-2.md')).toMatchObject({ failed: true })

    // JSON among other stdout, and the envelope's own fields, declare nothing.
    expect(reportOf([run(4, codeRunResult(`starting\n${b}`))], '/r/brief-2.md')).toBeUndefined()

    const envelopeShaped = JSON.stringify({ status: 'success', path: '/r/brief-2.md', report: { series: 'S' } })

    expect(reportOf([run(5, envelopeShaped)], '/r/brief-2.md')).toBeUndefined()
  })

  it('keeps the failed rewrite as the last word when the file is only mentioned again', () => {
    const b = declarationStdout('/r/brief-2.md', { series: 'Morning brief' })

    const messages = [
      run(2, codeRunResult(b)),
      run(3, codeRunResult(b, 'error')),
      { role: 'assistant', timestamp: day(6), content: 'Re-read MEDIA:/r/brief-2.md' } as SessionMessage
    ]

    const record = collectArtifactsForSession(session, messages, 'latest')[0]!

    expect(record.timestamp).toBe(day(6) * 1000)
    expect(record.report).toEqual({ series: 'Morning brief', failed: true, declaredAt: day(3) * 1000 })
  })
})
