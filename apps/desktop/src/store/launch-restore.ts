import { atom } from 'nanostores'

import { savedResumeLastSession } from '@/app/contrib/hooks/use-resume-last-session'

import { getLastFocusedChat } from './last-focused-chat'
import { $activeGatewayProfile, normalizeProfileKey } from './profile'
import { isReturningRemoteLaunch, remoteLaunchConnectionDescriptor, remoteLaunchTarget } from './remote-launch'
import { getRememberedSessionId } from './session'
import { isMainWindow, launchesOnThisMachine } from './windows'

const reopensLastChat = (): boolean => {
  if (!isMainWindow()) {
    return false
  }

  const remote = isReturningRemoteLaunch() ? remoteLaunchTarget() : null
  const profile = normalizeProfileKey(
    remote?.profile || window.hermesDesktop?.localProfile || $activeGatewayProfile.get()
  )

  if (remote && savedResumeLastSession(profile, remoteLaunchConnectionDescriptor(remote)) === false) {
    return false
  }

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

/** Re-evaluate after `installRemoteLaunchBoot` switches connection-scoped storage to the remote target. */
export function recomputeLaunchRestore(): void {
  if ($launchRestore.get() === 'declined') {
    return
  }

  $launchRestore.set(reopensLastChat() ? 'pending' : 'settled')
}

/** Ends a pending restore: the chat has opened, or there turned out to be none to reopen. */
export function settleLaunchRestore(to: 'declined' | 'settled' = 'settled'): void {
  if ($launchRestore.get() === 'pending') {
    $launchRestore.set(to)
  }
}
