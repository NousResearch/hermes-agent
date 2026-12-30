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

export function load() {
  if (cache) {
    return cache
  }

  try {
    if (!existsSync(file)) {
      cache = []

      return cache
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

    cache = entries.slice(-MAX)
  } catch {
    cache = []
  }

  return cache
}

/**
 * Recall `line` at once and save it. `ownerSaves` hands it to the gateway on this machine, which writes this
 * same file and leaves out a prompt with a credential in it; that prompt stays in this session's recall only.
 * Without an `ownerSaves`, or when it fails, the prompt is written here unchecked, so none goes missing.
 */
export function append(line: string, ownerSaves?: (text: string) => Promise<unknown>) {
  const trimmed = line.trim()

  if (!trimmed) {
    return
  }

  const items = load()

  if (items.at(-1) === trimmed) {
    return
  }

  items.push(trimmed)

  if (items.length > MAX) {
    items.splice(0, items.length - MAX)
  }

  if (!ownerSaves) {
    write(trimmed)

    return
  }

  // One at a time, so the file keeps the order the prompts were sent in.
  saves = saves.then(() => ownerSaves(trimmed)).then(
    () => undefined,
    () => write(trimmed)
  )
}

/** Resolves once every save asked for so far is done; exit waits on it. */
export const settled = () => saves

function write(text: string) {
  try {
    if (!existsSync(dir)) {
      mkdirSync(dir, { recursive: true })
    }

    const ts = new Date().toISOString().replace('T', ' ').replace('Z', '')

    const encoded = text
      .split('\n')
      .map(l => `+${l}`)
      .join('\n')

    appendFileSync(file, `\n# ${ts}\n${encoded}\n`)
  } catch {
    void 0
  }
}
