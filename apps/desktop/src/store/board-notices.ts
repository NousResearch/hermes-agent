import { atom } from 'nanostores'

import { persistBoolean, storedBoolean } from '@/lib/storage'

const KEY = 'hermes.desktop.boardNoticesInApp.v1'

/** Whether a Kanban board event (card done, blocked, failed) pops a toast inside the window. On by
 *  default. This covers only the in-app toast: the OS notification stays under the "Plugin
 *  notifications" switch, and the board itself is unchanged. */
export const $boardNoticesInApp = atom(storedBoolean(KEY, true))

$boardNoticesInApp.subscribe(on => persistBoolean(KEY, on))

export function setBoardNoticesInApp(on: boolean) {
  $boardNoticesInApp.set(on)
}
