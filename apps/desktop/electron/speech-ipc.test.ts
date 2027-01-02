/** The real ledger file under a temp userData: a commit made through the IPC handlers is read
 *  back after a "restart" (a fresh registration over the same directory). */
import { EventEmitter } from 'node:events'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it } from 'vitest'

import { registerSpeechIpc } from './speech-ipc'
import { CLAIM_CHANNEL, COMMIT_CHANNEL, CURSOR_CHANNEL, type LedgerIpc } from './speech-ledger-wiring'

const dirs: string[] = []

function boot(userData: string) {
  const handled = new Map<string, (event: unknown, arg?: unknown) => unknown>()

  const ipc: LedgerIpc = {
    handle: (channel, listener) => void handled.set(channel, listener),
    removeHandler: channel => void handled.delete(channel),
    on: () => undefined
  }

  const wired = registerSpeechIpc(ipc, userData, () => undefined)

  return { wired, call: (channel: string, arg?: unknown, sender?: unknown) => handled.get(channel)!({ sender }, arg) }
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

  it.each(['did-navigate', 'render-process-gone', 'destroyed'])(
    'frees what a page had claimed when that page is gone (%s)',
    async event => {
      const userData = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-speech-ledger-'))
      dirs.push(userData)

      const { call } = boot(userData)
      const page = new EventEmitter()
      const claim = (windowId: string, sender: EventEmitter) => call(CLAIM_CHANNEL, { turnId: 'turn:7', windowId }, sender)

      expect(await claim('before-reload', page)).toBe(true)
      expect(await claim('after-reload', page)).toBe(false)

      page.emit(event)
      expect(await claim('after-reload', page)).toBe(true)
    }
  )

  it('starts with the old records in memory when the file cannot be rewritten', async () => {
    const userData = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-speech-ledger-'))
    dirs.push(userData)

    const row = (turnId: string, at: number) =>
      `${JSON.stringify({ t: 'span', turnId, seq: 0, spanHash: 'h', charRange: { start: 0, end: 3 }, text: 'Hi.', status: 'played', at })}\n`

    fs.writeFileSync(path.join(userData, 'speech-ledger.jsonl'), row('turn:1', 0) + row('turn:2', Date.now()))
    fs.mkdirSync(path.join(userData, 'speech-ledger.jsonl.tmp')) // the rewrite's temp file cannot be opened

    const { call, wired } = boot(userData)

    expect(wired).toBe(true)
    await expect(call(CURSOR_CHANNEL, 'turn:2')).resolves.toMatchObject({ committedSpans: 1 })
  })

  it.skipIf(process.platform === 'win32')('keeps the reply text readable by its owner only', async () => {
    const userData = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-speech-ledger-'))
    dirs.push(userData)

    const file = path.join(userData, 'speech-ledger.jsonl')
    const modeOf = () => fs.statSync(file).mode & 0o777
    const span = { turnId: 'turn:7', seq: 0, spanHash: 'h', charRange: { start: 0, end: 3 }, text: 'Hi.', status: 'played' }

    await boot(userData).call(COMMIT_CHANNEL, { ...span, at: Date.now() })
    expect(modeOf()).toBe(0o600)

    fs.chmodSync(file, 0o644) // written by an earlier version
    boot(userData)
    expect(modeOf()).toBe(0o600)
  })
})
