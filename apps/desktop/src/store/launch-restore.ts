import { atom, computed } from 'nanostores'

import { getLastFocusedChat } from './last-focused-chat'
import { launchKeepsNewChat } from './left-on-new-chat'
import { $activeGatewayProfile, normalizeProfileKey } from './profile'
import { $remoteLaunchActive, $remoteLaunchPicture } from './remote-launch'
import { savedResumeLastSession } from './resume-last-session'
import { $activeSessionId, $freshDraftReady, $selectedStoredSessionId, getRememberedSessionId } from './session'
import { isMainWindow, launchesOnThisMachine } from './windows'

const reopensLastChat = (): boolean => {
  if (!isMainWindow() || launchKeepsNewChat()) {
    return false
  }

  if ($remoteLaunchActive.get()) {
    return Boolean($remoteLaunchPicture.get()?.lastSessionId)
  }

  const profile = normalizeProfileKey(window.hermesDesktop?.localProfile || $activeGatewayProfile.get())

  if (launchesOnThisMachine() && savedResumeLastSession(profile) === false) {
    return false
  }

  return Boolean(getLastFocusedChat() || getRememberedSessionId(profile))
}

/**
 * A launch lands on the new chat and, once its agent has listed it, moves to the chat that was open
 * at quit (`useRememberedNavigation`). While that is `pending` the pane already stands for that
 * chat. `declined`: the user started working in the new chat first, so it keeps the layout they
 * started in.
 */
export const $launchRestore = atom<'declined' | 'pending' | 'settled'>(reopensLastChat() ? 'pending' : 'settled')

export function recomputeLaunchRestore(): void {
  if ($launchRestore.get() !== 'declined') {
    $launchRestore.set(reopensLastChat() ? 'pending' : 'settled')
  }
}

/** Ends a pending restore: the chat has opened, or there turned out to be none to reopen. */
export function settleLaunchRestore(to: 'declined' | 'settled' = 'settled'): void {
  if ($launchRestore.get() === 'pending') {
    $launchRestore.set(to)
  }
}

/** The window still stands on the new chat it opened on: no chat has been open in it yet. */
const $launchDraft = atom(launchesOnThisMachine())

for (const store of [$freshDraftReady, $activeSessionId, $selectedStoredSessionId]) {
  store.listen(value => value && $launchDraft.set(false))
}

/** The main tab shows a new chat. Its draft is ready only once the gateway has opened, but a launch
 *  that reopens no chat is on that new chat from its first frame. */
export const $newChatShown = computed(
  [$freshDraftReady, $launchDraft, $launchRestore],
  (ready, launching, restore) => ready || (launching && restore === 'settled')
)
