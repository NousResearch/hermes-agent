import { atom } from 'nanostores'

export interface LoopNews {
  active: boolean
  /** On this window's clock. */
  at: number
}

/** The last thing each open chat said about its own /loop, for `$loopingSessionIds`. Keyed by stored id (the
 *  runtime id while a chat has none), so a stop is still known after the chat's tab closes. */
export const $loopNews = atom<Readonly<Record<string, LoopNews>>>({})

export function noteLoopNews(id: string, active: boolean): void {
  $loopNews.set({ ...$loopNews.get(), [id]: { active, at: Date.now() } })
}

/** A closed chat hears no more events, so "active" would never end; "stopped" stays, to outrank an older roster. */
export function forgetActiveLoopNews(id: string): void {
  const { [id]: dropped, ...rest } = $loopNews.get()

  if (dropped?.active) {
    $loopNews.set(rest)
  }
}
