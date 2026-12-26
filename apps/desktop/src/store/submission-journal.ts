/** Window lifetime is the durability boundary for browser sends. Clean keys can
 *  learn another window's changes; an unmirrored value (including a deletion)
 *  always wins over disk. Keep serialized snapshots, never live draft objects. */
const records = new Map<string, string>()
const dirty = new Set<string>()

function remember(key: string, value: string | null) {
  if (value === null) {
    records.delete(key)
  } else {
    records.set(key, value)
  }
}

function read(key: string): string | null {
  if (!dirty.has(key)) {
    try {
      remember(key, window.localStorage.getItem(key))
    } catch {
      /* storage denied: keep the last snapshot */
    }
  }
  return records.get(key) ?? null
}

function keys(): Set<string> {
  const names = new Set(records.keys())
  try {
    const storage = window.localStorage
    for (let index = 0; index < storage.length; index++) {
      const key = storage.key(index)
      if (key && !dirty.has(key)) {
        names.add(key)
      }
    }
  } catch {
    /* even acquiring or enumerating storage can throw */
  }
  return names
}

function write(key: string, value: string | null, required = false): boolean {
  // Only a legacy send without server deduplication requires durable admission protection.
  if (!required) {
    remember(key, value)
  }
  try {
    if (value === null) {
      window.localStorage.removeItem(key)
    } else {
      window.localStorage.setItem(key, value)
    }
  } catch (error) {
    if (required) {
      throw error
    }
    dirty.add(key)
    return false
  }
  if (required) {
    remember(key, value)
  }
  dirty.delete(key)
  return true
}

export const submissionJournal = { read, write, keys, needsMirror: (key: string) => dirty.has(key) }
