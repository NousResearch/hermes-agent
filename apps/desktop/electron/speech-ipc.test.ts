/** The real ledger file under a temp userData: a commit made through the IPC handlers is read
 *  back after a "restart" (a fresh registration over the same directory). */
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it } from 'vitest'

import { registerSpeechIpc } from './speech-ipc'
import { COMMIT_CHANNEL, CURSOR_CHANNEL, type LedgerIpc } from './speech-ledger-wiring'

const dirs: string[] = []

function boot(userData: string) {
  const handled = new Map<string, (event: unknown, arg?: unknown) => unknown>()

  const ipc: LedgerIpc = {
    handle: (channel, listener) => void handled.set(channel, listener),
    removeHandler: channel => void handled.delete(channel),
    on: () => undefined
  }

  const wired = registerSpeechIpc(ipc, userData, () => undefined)

  return { wired, call: (channel: string, arg?: unknown) => handled.get(channel)!(undefined, arg) }
}

afterEach(() => {
  for (const dir of dirs.splice(0)) {
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

describe('registerSpeechIpc', () => {
  it('persists a commit to speech-ledger.jsonl and reads it back after a restart', async () => {
    const userData = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-speech-ledger-'))
    dirs.push(userData)

    const first = boot(userData)

    expect(first.wired).toBe(true)
    await first.call(COMMIT_CHANNEL, {
      turnId: 'turn:7@local/default',
      seq: 0,
      spanHash: 'h0',
      charRange: { start: 0, end: 12 },
      text: 'Hello there.',
      status: 'played',
      at: Date.now()
    })

    expect(fs.readFileSync(path.join(userData, 'speech-ledger.jsonl'), 'utf8')).toContain('"t":"span"')

    const restarted = boot(userData)

    await expect(restarted.call(CURSOR_CHANNEL, 'turn:7@local/default')).resolves.toMatchObject({
      committedSpans: 1,
      spokenText: 'Hello there.'
    })
  })

  it('answers the cross-window cue claim once per key', () => {
    const userData = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-speech-ledger-'))
    dirs.push(userData)

    const { call } = boot(userData)

    expect(call('hermes:ambient:claim', 'turn-end:1')).toBe(true)
    expect(call('hermes:ambient:claim', 'turn-end:1')).toBe(false)
  })
})
