import { readKey, writeKey } from './storage'

/**
 * State that belongs to ONE window: which tabs it has open and how they are arranged.
 *
 * `localStorage` is shared by every window of the app (and every browser tab of the Webapp), and
 * each of them writes its whole set, so a refresh used to bring back whatever another window saved
 * last. A window therefore keeps its own copy in `sessionStorage`, which a refresh keeps and no
 * other window can see; `localStorage` holds the set the next launch opens with.
 */

/** Stored for "this window has none", so an empty set never falls back to another window's. */
const NONE = ''

/** Extra windows (New window, a popped-out chat, the HUD, a popped-out Browser) never decide what
 *  the next launch opens with. */
function savesForNextLaunch(): boolean {
  try {
    const params = new URLSearchParams(window.location.search)

    return params.get('peer') !== '1' && !params.get('win')
  } catch {
    return true
  }
}

/** Best-effort, like writeKey. */
function keepOwnCopy(key: string, value: null | string): void {
  try {
    window.sessionStorage.setItem(key, value ?? NONE)
  } catch {
    // Storage disabled or full: the shared copy is all there is.
  }
}

/** The first read keeps what it found (a set, or none) as this window's own. Tabs the user only
 *  looks at are never written back, so without it another window's save would replace them on
 *  refresh. A read never touches the shared copy. */
export function readWindowKey(key: string): null | string {
  let own: null | string = null

  try {
    own = window.sessionStorage.getItem(key)
  } catch {
    // Storage disabled: the shared copy is all there is.
  }

  if (own !== null) {
    return own === NONE ? null : own
  }

  const shared = readKey(key)
  keepOwnCopy(key, shared)

  return shared
}

export function writeWindowKey(key: string, value: null | string): void {
  keepOwnCopy(key, value)

  if (savesForNextLaunch()) {
    writeKey(key, value)
  }
}

/** Parsed JSON read; null on absence or malformed JSON, like `readJson`. */
export function readWindowJson<T>(key: string): null | T {
  try {
    return JSON.parse(readWindowKey(key) ?? 'null') as null | T
  } catch {
    return null
  }
}

export function writeWindowJson(key: string, value: unknown): void {
  writeWindowKey(key, value === null ? null : JSON.stringify(value))
}

/** A save another window asked for: that window already changed what the next launch opens with. */
export function writeOwnWindowJson(key: string, value: unknown): void {
  keepOwnCopy(key, value === null ? null : JSON.stringify(value))
}
