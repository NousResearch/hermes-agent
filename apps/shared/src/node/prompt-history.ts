// The Hermes prompt history file (`<HERMES_HOME>/.hermes_history`, the classic CLI's format), with
// HERMES_HOME read once at import.
import { appendFileSync, existsSync, mkdirSync, readFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { join } from 'node:path'

const MAX = 1000
const dir = process.env.HERMES_HOME ?? join(homedir(), '.hermes')
const file = join(dir, '.hermes_history')

let cache: string[] | null = null
let saves: Promise<void> = Promise.resolve()

function read(): string[] {
  try {
    if (!existsSync(file)) {
      return []
    }

    const entries: string[] = []
    let current: string[] = []

    for (const line of readFileSync(file, 'utf8').split('\n')) {
      if (line.startsWith('+')) {
        current.push(line.slice(1))
      } else if (current.length) {
        entries.push(current.join('\n'))
        current = []
      }
    }

    if (current.length) {
      entries.push(current.join('\n'))
    }

    return entries.slice(-MAX)
  } catch {
    return []
  }
}

export function load() {
  return (cache ??= read())
}

/**
 * Recall `line` at once, and save it once `ownerKeeps` (the gateway's `prompt.history.add`) says so. The
 * gateway holds the one credential check and writes its own copy of the file. A prompt it leaves out, or
 * could not judge, stays in this session's recall only: a cleared, unsent draft has no other copy.
 */
export function append(line: string, ownerKeeps: (text: string) => Promise<boolean>): Promise<void> {
  const trimmed = line.trim()
  const items = load()

  if (!trimmed || items.at(-1) === trimmed) {
    return saves
  }

  items.push(trimmed)

  if (items.length > MAX) {
    items.splice(0, items.length - MAX)
  }

  // One at a time, so the newest entry on disk tells whether the gateway already wrote this one.
  saves = saves
    .then(() => ownerKeeps(trimmed))
    .then(kept => {
      if (kept && read().at(-1) !== trimmed) {
        write(trimmed) // a gateway on another machine saved to its own home, not this one
      }
    })
    .catch(() => undefined)

  return saves
}

/** Resolves once every save asked for so far is done; exit waits on it. */
export const settled = () => saves

function write(text: string) {
  if (!existsSync(dir)) {
    mkdirSync(dir, { recursive: true })
  }

  const ts = new Date().toISOString().replace('T', ' ').replace('Z', '')

  const encoded = text
    .split('\n')
    .map(l => `+${l}`)
    .join('\n')

  appendFileSync(file, `\n# ${ts}\n${encoded}\n`, { mode: 0o600 })
}
