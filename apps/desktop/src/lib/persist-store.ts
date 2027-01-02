import type { WriteOptions } from '@/lib/storage'

/** Persist a store: the value it loads with (its default, or a heal of what
 *  was stored) as provisional, every later change as the user's. A load value
 *  equal to `fallback` (the store's default) is provisional even when it is
 *  already stored: older builds persisted every default at load, unmarked, and
 *  a default carries no choice the machine's shared store should take over
 *  another client's real one (#145536 re-review).
 *  `follow` keeps the store live when another window, or the machine's shared
 *  preferences, stores the key; an adopted value is never written back. */
export function persistStore<T>(
  store: { set(value: T): void; subscribe(listener: (value: T) => void): () => void },
  persist: (value: T, options: WriteOptions) => void,
  fallback: T,
  follow?: { key: string; read: () => T }
): () => void {
  let loading = true
  let adopting = false
  const fallbackJson = JSON.stringify(fallback)

  const stop = store.subscribe(value => {
    if (!adopting) {
      persist(value, loading ? { isDefault: JSON.stringify(value) === fallbackJson, provisional: true } : {})
    }
  })

  loading = false

  if (follow && typeof window !== 'undefined') {
    window.addEventListener('storage', event => {
      if (event.key !== follow.key) {
        return
      }

      adopting = true

      try {
        store.set(follow.read())
      } finally {
        adopting = false
      }
    })
  }

  return stop
}
