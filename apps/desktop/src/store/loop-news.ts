import { atom } from 'nanostores'

export interface LoopNews {
  active: boolean
  /** On this window's clock. */
  at: number
}

/** The last thing each open chat (by runtime id) said about its own /loop, for `$loopingSessionIds`. */
export const $loopNews = atom<Readonly<Record<string, LoopNews>>>({})

export function noteLoopNews(runtimeId: string, active: boolean): void {
  $loopNews.set({ ...$loopNews.get(), [runtimeId]: { active, at: Date.now() } })
}

export function forgetLoopNews(runtimeId: string): void {
  const { [runtimeId]: dropped, ...rest } = $loopNews.get()

  if (dropped) {
    $loopNews.set(rest)
  }
}
