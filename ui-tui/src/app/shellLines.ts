import type { Msg } from '../types.js'

import { captureDestination, isCurrentDestination, type SubmissionDestination } from './submissionDestination.js'

interface ShellLine {
  destination: SubmissionDestination
  done: boolean
  /** The typed command, then its output. */
  rows: Msg[]
}

// The gateway never stores a `!cmd` line, so a chat reopened from its history has none. The lines
// since the chat's last turn are kept here and shown again below that history.
let lines: ShellLine[] = []

/** Tracks a line that starts to run. The returned `finish` files its output, and shows it if its chat is open. */
export function trackShellLine(command: Msg, destination: SubmissionDestination, sys: (text: string) => void) {
  const line: ShellLine = { destination, done: false, rows: [command] }
  lines.push(line)

  return (output: string[]) => {
    line.done = true
    line.rows.push(...output.map((text): Msg => ({ role: 'system', text })))

    if (isOpen(destination)) {
      output.forEach(text => sys(text))
    }
  }
}

/** Shows the lines of the chat whose transcript was just rebuilt from its history. */
export function restoreShellLines(append: (msg: Msg) => void) {
  lines
    .filter(line => isOpen(line.destination))
    .flatMap(line => line.rows)
    .forEach(append)
}

/** A new turn goes below the finished lines of the open chat: they no longer belong at its end. */
export function forgetShellLines() {
  lines = lines.filter(line => !line.done || !isOpen(line.destination))
}

// A resumed chat can come back under a new live id: its stored id is the same conversation.
function isOpen(destination: SubmissionDestination): boolean {
  const { profileHome, storedSid } = captureDestination()

  return (
    isCurrentDestination(destination) ||
    (Boolean(storedSid) && storedSid === destination.storedSid && profileHome === destination.profileHome)
  )
}
