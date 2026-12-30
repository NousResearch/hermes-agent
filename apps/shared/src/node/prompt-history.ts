// The Hermes prompt history file (`<HERMES_HOME>/.hermes_history`, the classic CLI's format), with
// HERMES_HOME read once at import.
import { appendFileSync, existsSync, mkdirSync, readFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { join } from 'node:path'

const MAX = 1000
const dir = process.env.HERMES_HOME ?? join(homedir(), '.hermes')
const file = join(dir, '.hermes_history')

let cache: string[] | null = null
// Oldest entries trimmed off by `append`, so a position still names the same prompt after a trim.
let dropped = 0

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

/** The lasting position of the prompt at `index` of `load()`. */
export const position = (index: number) => dropped + index

/** Adds a prompt (the same one twice in a row stays one entry) and returns its lasting position. */
export function append(line: string): number | undefined {
  const trimmed = line.trim()

  if (!trimmed) {
    return undefined
  }

  const items = load()

  if (items.at(-1) === trimmed) {
    return position(items.length - 1)
  }

  items.push(trimmed)

  if (items.length > MAX) {
    dropped += items.splice(0, items.length - MAX).length
  }

  try {
    if (!existsSync(dir)) {
      mkdirSync(dir, { recursive: true })
    }

    const ts = new Date().toISOString().replace('T', ' ').replace('Z', '')

    const encoded = trimmed
      .split('\n')
      .map(l => `+${l}`)
      .join('\n')

    appendFileSync(file, `\n# ${ts}\n${encoded}\n`)
  } catch {
    void 0
  }

  return position(items.length - 1)
}
