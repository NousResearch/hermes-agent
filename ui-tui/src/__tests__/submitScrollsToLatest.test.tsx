import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { PassThrough } from 'node:stream'

import { renderSync, Text } from '@hermes/ink'
import React from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { patchUiState, resetUiState } from '../app/uiStore.js'
import { useComposerState } from '../app/useComposerState.js'
import { useSubmission } from '../app/useSubmission.js'
import { queueItem } from '../hooks/useQueue.js'

// The composer saves its queue and its history under HERMES_HOME.
const home = mkdtempSync(join(tmpdir(), 'ink-submit-scroll-'))

beforeEach(() => void vi.stubEnv('HERMES_HOME', home))

afterEach(() => {
  resetUiState()
  vi.unstubAllEnvs()
  rmSync(home, { force: true, recursive: true })
})

it('returns to the newest message for what the user sends, not for a queue that drains by itself', () => {
  resetUiState()
  patchUiState({ sid: 'owner' })

  const scrollToBottom = vi.fn()
  const gw = { isCanonical: false, request: vi.fn(() => new Promise(() => {})) } as any
  const submitRef = { current: (_value: string) => {} }
  let submission!: ReturnType<typeof useSubmission>

  function Harness() {
    const composer = useComposerState({ gw, submitRef, sys: vi.fn() })
    submission = useSubmission({
      appendMessage: vi.fn(),
      composerActions: composer.actions,
      composerRefs: composer.refs,
      composerState: composer.state,
      gw,
      scrollRef: { current: { scrollToBottom } as any },
      setLastUserMsg: vi.fn(),
      slashRef: { current: () => true },
      submitRef,
      sys: vi.fn()
    })

    return <Text>composer</Text>
  }

  const stream = (options: object) => Object.assign(new PassThrough(), options) as any

  const app = renderSync(<Harness />, {
    patchConsole: false,
    stderr: stream({}),
    stdin: stream({}),
    stdout: stream({ columns: 80, isTTY: false, rows: 20 })
  })

  const jumps = (send: () => void) => {
    scrollToBottom.mockClear()
    send()

    return scrollToBottom.mock.calls.length
  }

  // Enter twice on the empty composer while a reply runs: it only stops, or pushes a queued message out.
  const enterTwice = () => ['', ''].forEach(submission.submit)

  try {
    patchUiState({ busy: true })
    expect(jumps(enterTwice)).toBe(0)
    patchUiState({ busy: false })

    expect(jumps(() => submission.submit('/status'))).toBe(1)
    expect(jumps(() => submission.submit('hello'))).toBe(1)
    expect(jumps(() => submission.submit('!ls'))).toBe(1)
    expect(jumps(() => submission.submit('/queue later'))).toBe(1)
    expect(jumps(() => submission.dispatchSubmission(queueItem('forced')))).toBe(1)

    patchUiState({ busy: true })
    expect(jumps(enterTwice)).toBe(1)

    expect(jumps(() => submission.sendQueued(queueItem('drained')))).toBe(0)
    expect(jumps(() => submission.submit('/rewind'))).toBe(0)
  } finally {
    app.unmount()
    app.cleanup()
  }
})
