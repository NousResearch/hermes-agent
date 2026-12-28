import { errorMessageOf } from '@hermes/shared'
import { atom } from 'nanostores'

import { translateNow } from '@/i18n'
import { isBrowserHostedDesktop } from '@/lib/platform'
import { signedOutTitle } from '@/store/connection-names'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { dismissNotification, notify, notifyError } from '@/store/notifications'

/** The saved machines that refused this app's sign-in, each with the action that signs in again. An
 *  entry goes once a socket to the machine opens. */
export const $signedOutMachines = atom<Readonly<Record<string, () => void>>>({})

const noticeId = (connectionId: string) => `machine-signed-out:${connectionId}`

/** Open *target*'s own sign-in window. True once signed in; a failure is reported, a closed window is not.
 *  *stillWanted* is asked again after each step, since the person can move on while the window is open. */
export async function signInToGateway(
  target: { connectionId?: string; url: string },
  stillWanted: () => boolean = () => true
): Promise<boolean> {
  const desktop = window.hermesDesktop

  try {
    // The visible login must not settle immediately on the refused cookie.
    await desktop.oauthLogoutConnectionConfig(target.url)

    if (!stillWanted()) {
      return false
    }

    const result = await desktop.oauthLoginConnectionConfig(
      target.url,
      target.connectionId ? { authMode: 'oauth', connectionId: target.connectionId, kind: 'remote' } : undefined
    )

    if (!stillWanted() || result.cancelled) {
      return false
    }

    if (!result.connected) {
      notifyError(result.error, translateNow('boot.failure.signInFailed'))

      return false
    }

    // Signing in may change the account, so the saved chat list no longer speaks for this machine.
    // Loaded here: the store reaches back into the gateway pool that offers this sign-in.
    const { clearAllSidebarSnapshots } = await import('@/store/sidebar-snapshot')
    clearAllSidebarSnapshots()

    return true
  } catch (error) {
    if (stillWanted()) {
      notifyError(error, translateNow('boot.failure.signInFailed'))
    }

    return false
  }
}

/** A machine refused this app's sign-in, and only a new one reconnects it: one notice per machine, however
 *  many of its agents were refused, that signs in and then runs *reconnect*. Only a machine with its own
 *  sign-in window gets one; the caller reports any other. */
export function offerMachineSignIn(connectionId: null | string, error: unknown, reconnect: () => void): void {
  const row = $connectionsRegistry.get()?.connections.find(saved => saved.id === connectionId)
  const url = row?.kind === 'remote' && row.authMode === 'oauth' ? row.url : ''

  if (!row || !url || isBrowserHostedDesktop()) {
    return
  }

  let running = false

  const signIn = () => {
    if (running) {
      return
    }

    running = true
    void signInToGateway({ connectionId: row.id, url })
      .then(signedIn => signedIn && reconnect())
      .finally(() => (running = false))
  }

  $signedOutMachines.set({ ...$signedOutMachines.get(), [row.id]: signIn })
  notify({
    action: { label: translateNow('boot.errors.signInAgain'), onClick: signIn },
    detail: errorMessageOf(error),
    id: noticeId(row.id),
    kind: 'error',
    message: translateNow('boot.errors.gatewaySignInRequiredDetail'),
    title: signedOutTitle(row.id)
  })
}

/** The machine answered: its sign-in prompts no longer apply. */
export function machineSignedIn(connectionId: null | string): void {
  if (connectionId && $signedOutMachines.get()[connectionId]) {
    dismissNotification(noticeId(connectionId))
    const { [connectionId]: _answered, ...rest } = $signedOutMachines.get()
    $signedOutMachines.set(rest)
  }
}
