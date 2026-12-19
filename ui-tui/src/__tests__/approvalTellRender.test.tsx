import { EventEmitter } from 'node:events'
import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import { useStore } from '@nanostores/react'
import React from 'react'
import stripAnsi from 'strip-ansi'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $overlayState, patchOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import { approvalAnswers } from '../app/useApprovalAnswers.js'
import { PromptZone } from '../components/appOverlays.js'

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
  resetUiState()
  resetOverlayState()
})

it('a failed queue save keeps the typed instruction in the rendered prompt; Enter then denies once', async () => {
  patchUiState({ sid: 'owner' })
  const approval = { command: 'rm -rf build', description: 'recursive delete', requestId: 'r1' }
  const next = { command: 'pwd', description: 'second request', requestId: 'r2', smartDenied: true }
  patchOverlayState({ approval, queuedApprovals: [next] })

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
      <PromptZone
        cols={80}
        onApprovalChoice={choice => void answerApproval(choice)}
        onApprovalTell={answerApprovalTell}
        onClarifyCancel={vi.fn()}
        onClarifyQuestionAnswer={vi.fn()}
        onSecretSubmit={vi.fn()}
        onSudoSubmit={vi.fn()}
        onVaultCodeSubmit={vi.fn()}
        onVaultSaveLoginSubmit={vi.fn()}
        onVaultUnlockSubmit={vi.fn()}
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
    expect($overlayState.get().approval).toBe(next)

    // Enter on the promoted card must choose its first row, not submit the previous Tell again.
    stdin.send('\r')
    await settle(80)
    expect(respondWith.mock.calls.at(-1)?.slice(0, 2)).toEqual(['r2', { choice: 'once' }])
    expect(enqueue).toHaveBeenCalledTimes(2)
    expect($overlayState.get().approval).toBeNull()
  } finally {
    instance.unmount()
    instance.cleanup()
  }
})
