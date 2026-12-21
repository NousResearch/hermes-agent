import fs from 'node:fs'
import path from 'node:path'

export async function replaceAtomically(file: string, body: string): Promise<void> {
  const temp = path.join(path.dirname(file), `.${path.basename(file)}.${process.pid}.${Date.now()}.tmp`)

  try {
    await fs.promises.writeFile(temp, body, { encoding: 'utf8', mode: 0o600 })
    await fs.promises.rename(temp, file)
  } catch (error) {
    await fs.promises.rm(temp, { force: true }).catch(() => undefined)

    throw error
  }
}

// Preserve renderer submission order across the whole read/modify/write, including
// directory creation. A slow project directory must not stall unrelated settings.
export function createSettingsQueue() {
  const pending = new Map<string, Promise<void>>()

  function run<T>(file: string, operation: () => Promise<T>): Promise<T> {
    const next = (pending.get(file) ?? Promise.resolve()).then(operation)
    const finish = () => {
      if (pending.get(file) === tail) {
        pending.delete(file)
      }
    }
    const tail = next.then(finish, finish)
    pending.set(file, tail)
    return next
  }

  return {
    run,
    hasPending: () => pending.size > 0,
    drain: async () => {
      while (pending.size) {
        await Promise.all(pending.values())
      }
    }
  }
}
