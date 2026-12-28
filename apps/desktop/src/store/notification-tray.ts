/**
 * The notifications tray's state: which items are listed and whether any has news the person has
 * not seen (the bell's dot).
 *
 * Items are data, registered once in a table (`app/discovery/tray-items.tsx`); the tray never names
 * one. Each item publishes a state atom: `null` keeps it out of the tray, otherwise `news` is a
 * token for what it currently announces (an update's target version, say) or null when it is
 * listed with nothing new. A new token (the next update) lights the bell again. Clearing an item
 * takes it out of the tray until it announces something else (the next update). What was seen or
 * cleared is kept in this browser only.
 *
 * Reading is only ever an explicit act: the tray marks a row seen when its action runs or when
 * Mark all read is pressed. Merely opening the tray changes nothing, so a row never dims under
 * the pointer just because the popover rendered.
 */

import { computed, type ReadableAtom } from 'nanostores'

import { Codecs, persistentAtom } from '@/lib/persisted'

export interface TrayItemState {
  /** Identifies what the item announces; a different token is news again. Null: nothing new. */
  news: null | string
}

export interface TrayItemSource {
  /** Stable and unique among items: it namespaces the seen tokens. */
  id: string
  $state: ReadableAtom<null | TrayItemState>
  /** The item leaves the tray for a while (a disconnect) yet says the same when it returns: keep
   *  what was seen or cleared of it while it is away, instead of forgetting it with the rest. */
  keepWhileAbsent?: boolean
}

/** In-app presentation only, stored in this browser/device like the tray's read state.
 *  The scheduler, delivery targets, native notifications and routine attention stay untouched. */
export const $routineResultsMuted = persistentAtom(
  'hermes.desktop.notificationTray.muteRoutineResults.v1',
  false,
  Codecs.bool
)

const SEEN_KEY = 'hermes.desktop.notificationTray.seen.v1'

export const $traySeen = persistentAtom<string[]>(SEEN_KEY, [], Codecs.stringArray)

const CLEARED_KEY = 'hermes.desktop.notificationTray.cleared.v1'

/** What the person cleared, as the same tokens: an item with nothing new is cleared as `''`. */
export const $trayCleared = persistentAtom<string[]>(CLEARED_KEY, [], Codecs.stringArray)

/**
 * The key one item's current announcement is remembered under. Editorial notices share the ledger
 * (store/editorial-notices.ts) with a stable `published` token, so a re-delivery of the same notice
 * keeps whatever the person already read instead of resetting it.
 */
export function trayToken(id: string, news: string | null): string {
  return JSON.stringify([id, news ?? ''])
}

/** The item a stored token names, or null for anything unreadable. */
function tokenItemId(token: string): null | string {
  try {
    const parsed: unknown = JSON.parse(token)

    return Array.isArray(parsed) && typeof parsed[0] === 'string' ? parsed[0] : null
  } catch {
    return null
  }
}

export interface NotificationTray<T extends TrayItemSource> {
  /** The listed items in table order. */
  $listed: ReadableAtom<T[]>
  /** Listed items whose news is not seen yet, by id. */
  $unseen: ReadableAtom<ReadonlySet<string>>
  /** Everything listed now counts as seen. Tokens of news no longer announced are dropped. */
  markAllSeen: () => void
  /** Marks one item's current announcement as seen: its action or the tray's Mark all read ran. */
  markItemSeen: (id: string) => void
  /** Takes the item out of the tray until it announces something else. */
  clear: (id: string) => void
}

/** Adds tokens to a ledger without dropping any: the seen and cleared ledgers are shared with the
 *  editorial notices, so one surface must never rewrite another's entries. */
function addTokens(current: readonly string[], added: readonly string[]): string[] {
  const next = new Set(current)

  for (const token of added) {
    next.add(token)
  }

  return [...next]
}

export function createNotificationTray<T extends TrayItemSource>(items: readonly T[]): NotificationTray<T> {
  const ids = new Set<string>()

  for (const item of items) {
    if (ids.has(item.id)) {
      throw new Error(`notification tray: duplicate item id ${item.id}`)
    }

    ids.add(item.id)
  }

  const $states = computed(
    items.map(item => item.$state),
    (...states) => states
  )

  /** What each item says now, as a token: null while it has nothing to list. */
  const announced = (states: readonly (null | TrayItemState)[], index: number) =>
    states[index] ? trayToken(items[index]!.id, states[index]!.news ?? '') : null

  const $listed = computed([$states, $trayCleared], (states, cleared) =>
    items.filter((_, index) => {
      const token = announced(states, index)

      return token !== null && !cleared.includes(token)
    })
  )

  const currentTokens = (states: readonly (null | TrayItemState)[]) =>
    items.flatMap((item, index) => {
      const news = states[index]?.news

      return news ? [{ id: item.id, token: trayToken(item.id, news) }] : []
    })

  // Clearing is an answer to the news: a dismissed item leaves the bell at once rather than
  // keeping its dot lit until its action runs.
  const $unseen = computed([$states, $traySeen, $trayCleared], (states, seen, cleared) => {
    const known = new Set(seen)
    const dismissed = new Set(cleared)

    return new Set(
      currentTokens(states).flatMap(({ id, token }) =>
        known.has(token) || dismissed.has(token) ? [] : [id]
      )
    )
  })

  return {
    $listed,
    $unseen,
    markAllSeen: () => {
      const states = $states.get()
      const tokens = currentTokens(states).map(({ token }) => token)
      const live = new Set<null | string>(tokens)
      const seen = $traySeen.get()
      const kept = seen.filter(token => {
        const owner = tokenItemId(token)

        if (!owner || !ids.has(owner) || live.has(token)) {
          return true
        }

        const index = items.findIndex(item => item.id === owner)

        return index >= 0 && Boolean(items[index]?.keepWhileAbsent) && !states[index]
      })
      const next = addTokens(kept, tokens)

      if (next.length === seen.length && next.every((token, index) => token === seen[index])) {
        return
      }

      $traySeen.set(next)
    },
    markItemSeen: id => {
      const states = $states.get()
      const token = announced(states, items.findIndex(item => item.id === id))

      if (token === null) {
        return
      }

      $traySeen.set(addTokens($traySeen.get(), [token]))
    },
    clear: id => {
      const states = $states.get()
      const token = announced(states, items.findIndex(item => item.id === id))

      if (token === null) {
        return
      }

      const live = new Set(items.map((_, index) => announced(states, index)))
      const kept = $trayCleared.get().filter(existing => {
        const owner = tokenItemId(existing)

        if (!owner || !ids.has(owner) || live.has(existing)) {
          return true
        }

        const index = items.findIndex(item => item.id === owner)

        return index >= 0 && Boolean(items[index]?.keepWhileAbsent) && !states[index]
      })

      $trayCleared.set(addTokens(kept, [token]))
    }
  }
}
