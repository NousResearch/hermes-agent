// The `hermes:api` expected-404 seam.
//
// Electron logs "Error occurred in handler for 'hermes:api'" with a full stack
// trace for every rejected `ipcMain.handle` invoke, and offers no way to opt a
// handler out. Desktop's session resolution is a deliberate probe ladder
// (`resolveStoredSession`: cache -> active backend -> each other profile), so a
// 404 there is a normal rung outcome the renderer already handles, but each
// one printed a stack into the launching terminal.
//
// The handler therefore throws this for that one expected case, and the IPC
// envelope (`withCloudSignInSentinel`, apps/shared/src/cloud-signin-ipc.ts)
// resolves it as its `not-found` variant; preload rethrows it as an ordinary
// `Error` carrying the identical `404: <body>` message. The renderer sees
// exactly the rejection it saw before; only Electron's logging is bypassed.
// The variant is main's own envelope, so no response body can pose as one.

export class ExpectedApiNotFound extends Error {
  readonly expectedApiNotFound = true
}

export function isExpectedApiNotFound(error: unknown): error is ExpectedApiNotFound {
  return error instanceof ExpectedApiNotFound
}
