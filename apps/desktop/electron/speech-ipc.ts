/** Read-aloud's main-process IPC: the cross-window cue claim and the SpeechLedger file under userData. */

import fs from 'node:fs'
import path from 'node:path'

import { createAmbientClaimArbiter } from './event-dedupe'
import { createSpeechLedger } from './speech-ledger'
import { type LedgerIpc, wireSpeechLedger } from './speech-ledger-wiring'

/** The ledger holds reply text: readable by its owner only. */
const PRIVATE = 0o600

/** Append one line and fsync it: every ledger decision is durable before the call returns. */
function appendDurably(file: string, line: string): void {
  const fd = fs.openSync(file, 'a', PRIVATE)

  try {
    fs.writeSync(fd, line)
    fs.fsyncSync(fd)
  } finally {
    fs.closeSync(fd)
  }
}

/** Whole-file rewrite (startup prune) through a fsynced temp file and a rename, so a crash
 *  mid-write cannot lose every cursor. */
function rewriteDurably(file: string, text: string): void {
  const tmp = `${file}.tmp`
  const fd = fs.openSync(tmp, 'w', PRIVATE)

  try {
    fs.writeSync(fd, text)
    fs.fsyncSync(fd)
  } finally {
    fs.closeSync(fd)
  }

  fs.renameSync(tmp, file)
}

/** Register the ambient-cue claim, then open `speech-ledger.jsonl` under `userDataDir` and wire its
 *  IPC. Returns whether the ledger is wired. */
export function registerSpeechIpc(ipc: LedgerIpc, userDataDir: string, log: (message: string) => void): boolean {
  // Speech claims outlive instant cues so throttled peer windows cannot replay a reply.
  const ownsAmbientCue = createAmbientClaimArbiter()

  ipc.handle('hermes:ambient:claim', (_event, key) => ownsAmbientCue(String(key ?? '')))

  const file = path.join(userDataDir, 'speech-ledger.jsonl')

  try {
    fs.chmodSync(file, PRIVATE) // a file made before its mode was set, or restored from a backup
  } catch {
    // No file yet: the first append creates it.
  }

  const ledger = createSpeechLedger({
    readText: () => fs.readFileSync(file, 'utf8'),
    appendLine: line => appendDurably(file, line),
    writeText: text => rewriteDurably(file, text),
    warn: log
  })

  const wired = wireSpeechLedger(ipc, ledger, log)

  if (!wired) {
    log('speech ledger IPC gate closed: the renderer will use its in-memory ledger')
  }

  return wired
}
