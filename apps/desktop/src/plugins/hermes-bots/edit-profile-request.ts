/**
 * Ask Bot Mode to open its PROFILE EDITOR for a profile, from anywhere.
 *
 * Bot Mode owns the editor: `edit-profile-dialog.tsx` writes the bot's look, its
 * description and its advanced settings through the same RPCs the roster uses, and
 * nothing outside the plugin can render it. A second implementation elsewhere (a
 * sidebar plugin with its own "Edit profile" dialog) drifts from it by construction
 * — the fields are the same, the validation and the advanced panel are not.
 *
 * So the editor stays where it is and the REQUEST travels: a plugin dispatches
 * {@link BOT_PROFILE_EDIT_EVENT} on `window`, and the plugin answers by revealing the
 * pane that owns the dialog and recording the wish for it. `window` is the only
 * crossing point both sides share (the desktop runs one renderer), and it keeps this
 * module free of any new SDK surface to ship.
 *
 * The listener lives at PLUGIN scope (started from `register()`), not inside the
 * pane: the Bots pane is parked — unmounted — whenever another tab holds its zone's
 * active slot, which is exactly when a request arrives from some other plugin. The
 * wish is therefore an atom the pane consumes when it mounts, and consumes once.
 *
 * Nothing here touches credentials or the gateway: opening a dialog is a UI wish,
 * and an unread name is simply dropped by the pane that owns the roster.
 */
import { atom, host } from '@hermes/plugin-sdk'

import { ID } from './shared'

export const BOT_PROFILE_EDIT_EVENT = 'hermes:bots:edit-profile'

/** The pane that owns the editor, in the host's contribution-scoped form. */
export const BOT_PROFILE_EDIT_PANE = `${ID}:pane`

/** A request that has been received and not yet answered. Written at plugin scope
 *  so it outlives a parked pane; read and cleared by the pane that owns the dialog. */
export const $requestedProfileEdit = atom<null | string>(null)

export interface BotProfileEditRequest {
  name: string
}

/** Ask for the editor. Returns whether the request could be dispatched at all
 *  (false on a server render, where there is no window) — NOT whether a dialog
 *  opened: the pane may be unmounted and mount to answer it. */
export function requestBotProfileEditor(name: string): boolean {
  const clean = String(name || '').trim()

  if (!clean || typeof window === 'undefined') {
    return false
  }

  window.dispatchEvent(new CustomEvent<BotProfileEditRequest>(BOT_PROFILE_EDIT_EVENT, { detail: { name: clean } }))

  return true
}

/** Listen for those requests. Returns the unsubscribe. A malformed payload is
 *  dropped here; a name no roster row matches is dropped by the pane. */
export function onBotProfileEditRequest(handler: (name: string) => void): () => void {
  if (typeof window === 'undefined') {
    return () => {}
  }

  const listener = (event: Event) => {
    const detail = (event as CustomEvent<Partial<BotProfileEditRequest>>).detail
    const name = String(detail?.name || '').trim()

    if (name) {
      handler(name)
    }
  }

  window.addEventListener(BOT_PROFILE_EDIT_EVENT, listener)

  return () => window.removeEventListener(BOT_PROFILE_EDIT_EVENT, listener)
}

/** Answer edit requests for the lifetime of the plugin. Called from `register()`,
 *  so a request works whether or not the Bots pane is on screen: the wish is
 *  recorded and its pane revealed, and the pane opens the editor as soon as it has
 *  a roster to resolve the name against. */
export function watchBotProfileEditRequests(): () => void {
  return onBotProfileEditRequest(name => {
    $requestedProfileEdit.set(name)

    // `revealPane` is the host's verb for an explicit user action pulling a
    // contributed pane back on screen; feature-detect it on older desktops, where
    // the wish still lands if the pane happens to be up.
    if (typeof host.revealPane === 'function') {
      host.revealPane(BOT_PROFILE_EDIT_PANE)
    }
  })
}
