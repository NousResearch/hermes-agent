import type { Session } from 'electron'

/**
 * Permissions a preview guest may use.
 *
 * The preview pane loads arbitrary remote pages into its own <webview> session.
 * Chromium's default for a session with no permission handler is to grant every
 * request (ElectronPermissionManager::RequestPermissionsWithDetails), so this
 * policy is deny-by-default. Fullscreen stays allowed for <video controls>, and
 * clipboard-sanitized-write keeps a page's own "Copy" buttons working
 * (navigator.clipboard.writeText); neither grants access to the user's devices,
 * location, notifications or clipboard contents (clipboard-read stays denied).
 */
const ALLOWED_PREVIEW_PERMISSIONS = new Set(['fullscreen', 'automatic-fullscreen', 'clipboard-sanitized-write'])

export function isPreviewGuestPermissionAllowed(permission: string): boolean {
  return ALLOWED_PREVIEW_PERMISSIONS.has(permission)
}

/**
 * Install the preview permission policy on one preview-family session.
 *
 * Both hooks are needed: the async request handler covers the prompt-style path
 * and the synchronous check handler covers getUserMedia on Windows, where the
 * check can run without a request handler. Re-installing on the same session is
 * harmless; Session handlers are last-writer-wins.
 */
export function installPreviewGuestPermissionPolicy(session: Session): void {
  session.setPermissionRequestHandler((_webContents, permission, callback) => {
    callback(isPreviewGuestPermissionAllowed(permission as string))
  })

  session.setPermissionCheckHandler((_webContents, permission) => {
    return isPreviewGuestPermissionAllowed(permission as string)
  })
}
