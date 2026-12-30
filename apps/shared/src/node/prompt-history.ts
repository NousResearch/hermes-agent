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

/** Who saves prompts typed on the gateway's own machine. Both leave out a prompt with a credential in it. */
export interface PromptSaver {
  gateway: (prompt: string) => Promise<unknown>
  /** For prompts the gateway did not save: it refused, is down, or hangs while the user quits. */
  local: (prompts: string[]) => Promise<unknown>
}

/** Prompts not known to be saved yet, oldest first. `local` is set once they were handed to `saver.local`. */
interface Unsaved { local?: Promise<void>; prompt: string; saver: PromptSaver }
const unsaved = new Set<Unsaved>()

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
 * Recall `line` at once and save it. `saver` hands it to the gateway on this machine, which writes this same
 * file and leaves out a prompt with a credential in it; that prompt stays in this session's recall only.
 * Without a `saver` (a gateway elsewhere) the prompt is written here unchecked.
 */
export function append(line: string, saver?: PromptSaver) {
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

  if (!saver) {
    write(trimmed)

    return
  }

  const entry: Unsaved = { prompt: trimmed, saver }
  unsaved.add(entry)

  // One at a time, so the file keeps the order the prompts were sent in.
  saves = saves.then(() => save(entry))
}

async function save(entry: Unsaved) {
  try {
    if (!entry.local) {
      await entry.saver.gateway(entry.prompt)
    }
  } catch {
    // Quitting may have saved it meanwhile.
    await (entry.local ?? saveLocally([entry]))
  } finally {
    unsaved.delete(entry)
  }
}

/** Unchecked only when the check itself cannot run (no working Python), so no prompt goes missing. */
function saveLocally(entries: Unsaved[]) {
  const prompts = entries.map(entry => entry.prompt)

  const done = entries[0]!.saver.local(prompts).then(
    () => undefined,
    () => prompts.forEach(write)
  )

  entries.forEach(entry => (entry.local = done))

  return done
}

export const hasUnsaved = () => unsaved.size > 0

/** Give `saver.local` every prompt the gateway has not saved. The handover is synchronous, so an exit that
 *  waits for nothing (a second Ctrl+C) can call it last. */
export function saveUnsavedLocally(): Promise<unknown> {
  const started = [...unsaved].flatMap(entry => entry.local ?? [])
  const left = [...unsaved].filter(entry => !entry.local)

  return Promise.all(left.length ? [...started, saveLocally(left)] : started)
}

/** Before exit: give the gateway `graceMs` to finish, then save locally whatever it has not. */
export async function finishSaving(graceMs: number) {
  if (!unsaved.size) {
    return
  }

  await Promise.race([saves, new Promise(resolve => setTimeout(resolve, graceMs))])
  await saveUnsavedLocally()
}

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
