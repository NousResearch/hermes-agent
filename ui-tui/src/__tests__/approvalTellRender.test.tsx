import { EventEmitter } from 'node:events'
import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import { useStore } from '@nanostores/react'
import React from 'react'
import stripAnsi from 'strip-ansi'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $composing, $isBlocked, $overlayState, patchOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { approvalAnswers } from '../app/useApprovalAnswers.js'
import { APPROVAL_KEY_GRACE_MS, ApprovalPrompt } from '../components/prompts.js'
import { DEFAULT_THEME } from '../theme.js'

// Drives a real Ink ApprovalPrompt through "No, and tell Hermes what to do instead" when the
// fallback queue save fails: the typed words must stay in the mounted prompt, no deny may go out,
// and Enter once the save works again must send exactly one deny.

class FakeTty extends EventEmitter {
  isRaw = false
  isTTY = true
  readableLength = 0
  private pending: string[] = []
  ref(): void {}
  unref(): void {}
  read(): string | null {
    const next = this.pending.shift() ?? null
    this.readableLength = this.pending.length

    return next
  }
  send(chunk: string): void {
    this.pending.push(chunk)
    this.readableLength = this.pending.length
    this.emit('readable')
  }
  setEncoding(): this {
    return this
  }
  setRawMode(mode: boolean): this {
    this.isRaw = mode

    return this
  }
}

const settle = (ms = 40) => new Promise(resolve => setTimeout(resolve, ms))

beforeEach(() => {
  resetUiState()
  resetOverlayState()
})

afterEach(() => {
  $composing.set(false)
  resetUiState()
  resetOverlayState()
})

it('a failed queue save keeps the typed instruction in the rendered prompt; Enter then denies once', async () => {
  patchUiState({ sid: 'owner' })
  const approval = { command: 'rm -rf build', description: 'recursive delete', requestId: 'r1' }
  patchOverlayState({ approval })

  let full = true
  const respondWith = vi.fn((_id: string, _result: unknown, done: () => void) => done())

  const enqueue = vi.fn((_text: string) => {
    if (full) {
      throw new Error('ENOSPC: no space left on device')
    }
  })

  function Host() {
    const overlay = useStore($overlayState)

    if (!overlay.approval) {
      return null
    }

    const { answerApproval, answerApprovalTell } = approvalAnswers({
      approval: overlay.approval,
      canonical: false,
      enqueue: enqueue as any,
      respondWith,
      rpc: vi.fn(async () => ({ status: 'rejected' })) as any,
      sys: vi.fn()
    })

    return (
      <ApprovalPrompt
        cols={80}
        onChoice={choice => void answerApproval(choice)}
        onTell={answerApprovalTell}
        req={overlay.approval}
        t={DEFAULT_THEME}
      />
    )
  }

  const stdin = new FakeTty()
  const stdout = Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 40 })
  const frames: string[] = []
  stdout.on('data', chunk => frames.push(chunk.toString()))

  const instance = renderSync(<Host />, {
    patchConsole: false,
    stderr: new PassThrough() as any,
    stdin: stdin as any,
    stdout: stdout as any
  })

  try {
    await settle()
    stdin.send('5')
    await settle()

    for (const ch of 'do Y instead') {
      stdin.send(ch)
    }

    await settle()
    expect(stripAnsi(frames.join(''))).toContain('do Y instead')

    frames.length = 0
    stdin.send('\r')
    await settle(80)

    expect(enqueue).toHaveBeenCalledTimes(1)
    expect(respondWith).not.toHaveBeenCalled()
    expect($overlayState.get().approval).toBe(approval)

    // The prompt kept its input: a further keystroke extends the same words on screen.
    frames.length = 0
    stdin.send('!')
    await settle()
    expect(stripAnsi(frames.join(''))).toContain('do Y instead!')

    full = false
    stdin.send('\r')
    await settle(80)

    expect(enqueue).toHaveBeenCalledTimes(2)
    expect(enqueue.mock.calls.at(-1)?.[0]).toBe('do Y instead!')
    expect(respondWith.mock.calls.map(([, result]) => result)).toEqual([{ choice: 'deny' }])
    expect($overlayState.get().approval).toBeNull()
  } finally {
    instance.unmount()
    instance.cleanup()
  }
})

it.each([
  { draft: '', keys: ['w', 'hat is 17?'], optional: true, choice: null, composer: 'what is 17?' },
  { draft: '', keys: ['1 more thing'], optional: true, choice: null, composer: '1 more thing' }, // one read
  { draft: '', keys: ['hello\x1b[13u'], optional: true, choice: null, composer: 'hello' }, // text and Enter in one read
  { draft: 'what is ', keys: ['1', '\r'], optional: true, choice: null, composer: 'what is ' }, // the composer has the keys
  { draft: '', keys: ['1'], optional: true, choice: 'once', composer: '' },
  { draft: '', keys: ['\r'], optional: true, choice: 'once', composer: '' },
  { draft: 'what is ', keys: ['w', '1'], optional: undefined, choice: 'once', composer: 'what is ' } // required
])('typing over a job suggestion writes a message and never allows it: $keys after "$draft"', async row => {
  const onChoice = vi.fn()
  const stdin = new FakeTty()
  let composer = row.draft
  const req = { choices: ['once', 'deny'], command: '', description: 'Schedule "Pack"', kind: 'schedule', optional: row.optional, requestId: 'r1' }
  patchOverlayState({ approval: req })
  $composing.set(Boolean(composer))
  expect($isBlocked.get()).toBe(!(row.draft && row.optional)) // else the message box is on screen

  const onType = (text: string) => {
    composer += text
    $composing.set(true)
  }

  const instance = renderSync(
    <ApprovalPrompt cols={80} onChoice={onChoice} onTell={vi.fn()} onType={onType} req={req} t={DEFAULT_THEME} />,
    {
      patchConsole: false,
      stderr: new PassThrough() as any,
      stdin: stdin as any,
      stdout: Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 40 }) as any
    }
  )

  // The card has been on screen past the window that drops approving keys, so only typing can save it from an allow.
  const now = Date.now
  const clock = vi.spyOn(Date, 'now').mockImplementation(() => now() + APPROVAL_KEY_GRACE_MS)

  try {
    await settle()
    row.keys.forEach(key => stdin.send(key))
    await settle(80)
    expect(onChoice.mock.calls.map(([choice]) => choice)).toEqual(row.choice ? [row.choice] : [])
    expect(composer).toBe(row.composer)
  } finally {
    clock.mockRestore()
    instance.unmount()
    instance.cleanup()
  }
})

const UP = '\x1b[A'
const COMMAND = { command: 'rm -rf build', description: 'recursive delete', requestId: 'r1' }

const BATCH = {
  choices: ['once', 'deny'],
  command: '',
  description: 'Schedule 2 jobs',
  jobs: [1, 2].map(index => ({ index, name: `job ${index}`, summary: `job ${index}` })),
  kind: 'schedule',
  requestId: 'r1'
}

const EARLY = 0
const LATER = APPROVAL_KEY_GRACE_MS

it.each([
  { keys: ['n', 'o', '\r'], answers: [['deny']] },
  { keys: ['no\x1b[13u'], answers: [['deny']] }, // text and Enter in one read
  { keys: ['no', '\r'], req: BATCH, answers: [['deny']] },
  { keys: ['\r'], answers: [['once']] }, // nothing typed: Enter confirms the highlighted row, as before
  { keys: ['no', UP, '\r'], answers: [['always']] }, // one row above Deny, picked on purpose
  { keys: ['no\r'], answers: [['deny']] }, // the same with a plain Enter, which Ink releases once input is quiet
  { keys: ['lo', '\r'], age: EARLY, answers: [] } // the end of a message the card interrupted
])('text typed at a required approval never lets Enter allow it: $keys', async ({ age = LATER, answers, keys, req = COMMAND }) => {
  const onChoice = vi.fn()
  const stdin = new FakeTty()
  patchOverlayState({ approval: req })
  const start = Date.now()
  const clock = vi.spyOn(Date, 'now').mockReturnValue(start)

  const instance = renderSync(
    <ApprovalPrompt cols={80} onChoice={onChoice} onTell={vi.fn()} req={req} t={DEFAULT_THEME} />,
    {
      patchConsole: false,
      stderr: new PassThrough() as any,
      stdin: stdin as any,
      stdout: Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 40 }) as any
    }
  )

  try {
    await settle()
    clock.mockReturnValue(start + age)

    for (const key of keys) {
      stdin.send(key)
      await settle()
    }

    await vi.waitFor(() => expect(onChoice.mock.calls).toEqual(answers), 2000)
  } finally {
    clock.mockRestore()
    instance.unmount()
    instance.cleanup()
  }
})
