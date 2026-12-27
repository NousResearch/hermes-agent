import type { Session } from 'electron'

import type { MediaPermissionRequestDetails } from './media-capture-permission'

/**
 * One permission decision, shared by a session's request and check hooks.
 *
 * The check hook carries no request metadata, so it calls the predicate with
 * `undefined` details; a predicate that refines on details must treat absent
 * metadata the way it wants the check path to answer.
 */
export type SessionPermissionPredicate = (
  permission: string,
  details: MediaPermissionRequestDetails | undefined
) => boolean

type PermissionHookSession = Pick<Session, 'setPermissionCheckHandler' | 'setPermissionRequestHandler'>

/**
 * Install one predicate as both permission hooks of `session`.
 *
 * Electron grants every request on a session that has no request handler, so
 * every session that loads remote pages needs this. Both hooks are needed: the
 * async request handler covers the prompt-style path and the synchronous check
 * handler covers `navigator.permissions` and getUserMedia on Windows. Handlers
 * are last-writer-wins, so re-installing on the same session is harmless.
 * Returns the session so a creation site can wrap `session.fromPartition()`.
 */
export function installSessionPermissionPolicy<S extends PermissionHookSession>(
  session: S,
  isAllowed: SessionPermissionPredicate
): S {
  session.setPermissionRequestHandler((_webContents, permission, callback, details) => {
    callback(isAllowed(permission as string, details))
  })

  session.setPermissionCheckHandler((_webContents, permission) => isAllowed(permission as string, undefined))

  return session
}

/** For sessions whose pages never need a browser permission (link titles, sign-in windows). */
export const denyAllPermissions: SessionPermissionPredicate = () => false

/** Allow exactly the listed permission strings; everything else is refused. */
export function allowOnlyPermissions(permissions: readonly string[]): SessionPermissionPredicate {
  const allowed = new Set(permissions)

  return permission => allowed.has(permission)
}
