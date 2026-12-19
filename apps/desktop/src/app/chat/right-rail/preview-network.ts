/**
 * Renderer half of the preview console's failed-request watch.
 *
 * Main (electron/preview-network-watch.ts) watches ONE guest webContents and
 * sends each failure tagged with that guest's id. Each tab registers its own
 * console store under its guest id here, so a failure can only land in the
 * tab whose page made the request.
 */

import type { FailedRequest, FailedRequestInput, PreviewConsoleState } from './preview-console-state'

/** Each watched guest's tab, and the id of the watch it started there. */
const tabsByGuest = new Map<number, { state: PreviewConsoleState; watchId: number }>()
let stopListening: (() => void) | null = null
let lastWatchId = 0

type NetworkEventTarget = { watchId: number; webContentsId: number }

const optionalString = (value: unknown): string | undefined =>
  typeof value === 'string' && value ? value.slice(0, 600) : undefined

/** Parse main's event payload where it enters the renderer. */
export function parseNetworkEvent(
  payload: unknown
): null | (NetworkEventTarget & ({ ended: true } | { request: FailedRequestInput })) {
  const record = payload as {
    event?: { kind?: unknown; request?: Record<string, unknown> }
    watchId?: unknown
    webContentsId?: unknown
  }
  const webContentsId = record?.webContentsId
  const watchId = record?.watchId

  if (!Number.isSafeInteger(webContentsId) || !Number.isSafeInteger(watchId) || !record.event) {
    return null
  }

  const target = { watchId: watchId as number, webContentsId: webContentsId as number }

  if (record.event.kind === 'ended') {
    return { ...target, ended: true }
  }

  const request = record.event.request
  const url = optionalString(request?.url)

  if (record.event.kind !== 'request' || !request || !url) {
    return null
  }

  const status = Number(request.status)

  return {
    ...target,
    request: {
      error: optionalString(request.error),
      initiator: optionalString(request.initiator),
      method: optionalString(request.method) ?? 'GET',
      status: Number.isInteger(status) ? status : undefined,
      type: optionalString(request.type),
      url
    }
  }
}

function ensureListening() {
  if (stopListening) {
    return
  }

  stopListening =
    window.hermesDesktop?.previewNetwork?.onEvent(payload => {
      const parsed = parseNetworkEvent(payload)
      const tab = parsed ? tabsByGuest.get(parsed.webContentsId) : undefined

      // Events of an earlier watch on this guest (a stop answered after the
      // restart) belong to nobody now.
      if (!parsed || !tab || tab.watchId !== parsed.watchId) {
        return
      }

      if ('ended' in parsed) {
        tabsByGuest.delete(parsed.webContentsId)
        tab.state.setNetworkWatch({ status: 'off' })

        return
      }

      tab.state.appendRequest(parsed.request)
    }) ?? null
}

export function previewNetworkAvailable(): boolean {
  return Boolean(window.hermesDesktop?.previewNetwork)
}

/** Start the watch on `webContentsId` for the tab owning `state`. */
export async function startPreviewNetworkWatch(webContentsId: number, state: PreviewConsoleState): Promise<void> {
  const bridge = window.hermesDesktop?.previewNetwork

  if (!bridge) {
    return
  }

  ensureListening()
  const tab = { state, watchId: ++lastWatchId }
  tabsByGuest.set(webContentsId, tab)
  state.setNetworkWatch({ status: 'starting' })

  try {
    const { expiresAt } = await bridge.start(webContentsId, tab.watchId)

    if (tabsByGuest.get(webContentsId) === tab) {
      state.setNetworkWatch({ expiresAt, status: 'on' })
    }
  } catch (error) {
    // A failed start the tab already stopped or replaced changes nothing.
    if (tabsByGuest.get(webContentsId) !== tab) {
      return
    }

    tabsByGuest.delete(webContentsId)
    state.setNetworkWatch({ error: error instanceof Error ? error.message : String(error), status: 'off' })
  }
}

/** Stop the tab's watch (toggle off, or its guest is going away). */
export function stopPreviewNetworkWatch(webContentsId: number, state: PreviewConsoleState): void {
  const tab = tabsByGuest.get(webContentsId)

  if (tab?.state !== state) {
    return
  }

  tabsByGuest.delete(webContentsId)
  state.setNetworkWatch({ status: 'off' })
  void window.hermesDesktop?.previewNetwork?.stop(webContentsId, tab.watchId).catch(() => undefined)
}

/** The guest id of a mounted `<webview>`, or null before it attaches. */
export function guestIdOf(webview: null | { getWebContentsId?: () => number }): null | number {
  try {
    const id = webview?.getWebContentsId?.()

    return Number.isSafeInteger(id) ? (id as number) : null
  } catch {
    // Electron throws until the guest has attached (before dom-ready).
    return null
  }
}

/** The console toggle: start the watch on the tab's live guest, or stop it. */
export function togglePreviewNetworkWatch(
  webview: null | { getWebContentsId?: () => number },
  state: PreviewConsoleState
): void {
  const id = guestIdOf(webview)

  if (id === null) {
    state.setNetworkWatch({ error: 'not-ready', status: 'off' })

    return
  }

  if (state.$networkWatch.get().status === 'off') {
    state.clearRequests()
    void startPreviewNetworkWatch(id, state)
  } else {
    stopPreviewNetworkWatch(id, state)
  }
}

/** The strip's short form. Not `compactUrl`: re-parsing would percent-encode the `?…` mark. */
export const withoutScheme = (url: string): string => url.replace(/^https?:\/\//i, '')

/** The pane's toggle handler, or undefined where the host cannot watch a guest (no `<webview>`). */
export function networkWatchToggle(
  usesWebview: boolean,
  webviewRef: { current: null | { getWebContentsId?: () => number } },
  state: PreviewConsoleState
): (() => void) | undefined {
  return usesWebview && previewNetworkAvailable()
    ? () => togglePreviewNetworkWatch(webviewRef.current, state)
    : undefined
}

/** One line for the strip's copy and the chat draft: no query, headers or body ever reach it. */
export function formatFailedRequest(request: FailedRequest) {
  const outcome = request.status ? String(request.status) : request.error || 'failed'
  const context = [request.type, request.initiator && `from ${request.initiator}`].filter(Boolean).join(', ')
  const repeats = request.count > 1 ? ` ×${request.count}` : ''

  return `${request.method} ${request.url} → ${outcome}${repeats}${context ? ` (${context})` : ''}`
}
