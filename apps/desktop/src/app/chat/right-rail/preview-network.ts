/**
 * Renderer half of the preview console's failed-request watch.
 *
 * Main (electron/preview-network-watch.ts) watches ONE guest webContents and
 * sends each failure tagged with that guest's id. Each tab registers its own
 * console store under its guest id here, so a failure can only land in the
 * tab whose page made the request.
 */

import type { FailedRequest, FailedRequestInput, PreviewConsoleState } from './preview-console-state'

const tabsByGuest = new Map<number, PreviewConsoleState>()
let stopListening: (() => void) | null = null

const optionalString = (value: unknown): string | undefined =>
  typeof value === 'string' && value ? value.slice(0, 600) : undefined

/** Parse main's event payload where it enters the renderer. */
export function parseNetworkEvent(
  payload: unknown
): null | { ended: true; webContentsId: number } | { request: FailedRequestInput; webContentsId: number } {
  const record = payload as { event?: { kind?: unknown; request?: Record<string, unknown> }; webContentsId?: unknown }
  const webContentsId = record?.webContentsId

  if (!Number.isSafeInteger(webContentsId) || !record.event) {
    return null
  }

  if (record.event.kind === 'ended') {
    return { ended: true, webContentsId: webContentsId as number }
  }

  const request = record.event.request
  const url = optionalString(request?.url)

  if (record.event.kind !== 'request' || !request || !url) {
    return null
  }

  const status = Number(request.status)

  return {
    request: {
      error: optionalString(request.error),
      initiator: optionalString(request.initiator),
      method: optionalString(request.method) ?? 'GET',
      status: Number.isInteger(status) ? status : undefined,
      type: optionalString(request.type),
      url
    },
    webContentsId: webContentsId as number
  }
}

function ensureListening() {
  if (stopListening) {
    return
  }

  stopListening =
    window.hermesDesktop?.previewNetwork?.onEvent(payload => {
      const parsed = parseNetworkEvent(payload)
      const state = parsed ? tabsByGuest.get(parsed.webContentsId) : undefined

      if (!parsed || !state) {
        return
      }

      if ('ended' in parsed) {
        tabsByGuest.delete(parsed.webContentsId)
        state.setNetworkWatch({ status: 'off' })

        return
      }

      state.appendRequest(parsed.request)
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
  tabsByGuest.set(webContentsId, state)
  state.setNetworkWatch({ status: 'starting' })

  try {
    const { expiresAt } = await bridge.start(webContentsId)

    if (tabsByGuest.get(webContentsId) === state) {
      state.setNetworkWatch({ expiresAt, status: 'on' })
    }
  } catch (error) {
    tabsByGuest.delete(webContentsId)
    state.setNetworkWatch({ error: error instanceof Error ? error.message : String(error), status: 'off' })
  }
}

/** Stop the tab's watch (toggle off, or its guest is going away). */
export function stopPreviewNetworkWatch(webContentsId: number, state: PreviewConsoleState): void {
  if (tabsByGuest.get(webContentsId) !== state) {
    return
  }

  tabsByGuest.delete(webContentsId)
  state.setNetworkWatch({ status: 'off' })
  void window.hermesDesktop?.previewNetwork?.stop(webContentsId).catch(() => undefined)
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
  return usesWebview && previewNetworkAvailable() ? () => togglePreviewNetworkWatch(webviewRef.current, state) : undefined
}

/** One line for the strip's copy and the chat draft: no query, headers or body ever reach it. */
export function formatFailedRequest(request: FailedRequest) {
  const outcome = request.status ? String(request.status) : request.error || 'failed'
  const context = [request.type, request.initiator && `from ${request.initiator}`].filter(Boolean).join(', ')
  const repeats = request.count > 1 ? ` ×${request.count}` : ''

  return `${request.method} ${request.url} → ${outcome}${repeats}${context ? ` (${context})` : ''}`
}
