import { atom } from 'nanostores'

import { getLastFocusedChat } from './last-focused-chat'
import { $activeGatewayProfile } from './profile'
import { getRememberedSessionId } from './session'
import { isMainWindow } from './windows'

const reopensLastChat = (): boolean =>
  isMainWindow() && Boolean(getLastFocusedChat() || getRememberedSessionId($activeGatewayProfile.get()))

/**
 * A launch lands on the new chat and, once its agent has listed it, moves to the chat that was open
 * at quit (`useRememberedNavigation`). While that is `pending` the pane already stands for that
 * chat. `declined`: the user started working in the new chat first, so it keeps the layout they
 * started in.
 */
export const $launchRestore = atom<'declined' | 'pending' | 'settled'>(reopensLastChat() ? 'pending' : 'settled')

/** Ends a pending restore: the chat has opened, or there turned out to be none to reopen. */
export function settleLaunchRestore(to: 'declined' | 'settled' = 'settled'): void {
  if ($launchRestore.get() === 'pending') {
    $launchRestore.set(to)
  }
}
