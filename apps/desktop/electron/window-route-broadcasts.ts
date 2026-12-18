import { BrowserWindow } from 'electron'

// Pushes main sends every window when a backend route changes under it, so each window ends or
// re-dials what it holds for that route by its own sockets.

// Registry lifecycle push: a connection was removed or materially edited, so
// every window must tear down (and, for edits, re-dial) its secondary sockets
// scoped to that connection. Without this, a removed remote/cloud source keeps
// its renderer WebSocket open and streaming as a ghost, and an edited one
// keeps talking to the OLD endpoint indefinitely.
export function broadcastConnectionsChanged(payload: { connectionId: string; reason: 'removed' | 'saved' | 'updated' }) {
  for (const win of BrowserWindow.getAllWindows()) {
    const { webContents } = win

    if (webContents && !webContents.isDestroyed()) {
      webContents.send('hermes:connections:changed', payload)
    }
  }
}

// Tells windows a profile's untagged route moved (hermes:connection:route-changed), before the old
// route is torn down or redialed, so state kept for the endpoint it left (unsaved project
// instructions, their requests) ends first. `primary`: the window primary's route moved too.
export function broadcastProfileRouteChanged({ primary, profile }: { primary: boolean; profile: null | string }): void {
  const detail = { ...(profile ? { profile } : {}), ...(primary ? { primary: true } : {}) }

  for (const win of BrowserWindow.getAllWindows()) {
    if (!win.isDestroyed() && !win.webContents.isDestroyed()) {
      win.webContents.send('hermes:connection:route-changed', detail)
    }
  }
}
