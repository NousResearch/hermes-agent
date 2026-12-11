/**
 * `ctx.onRequest(name, handler)`: a plugin's desktop half answering its own
 * Python half. The backend's `ctx.request_client(session_id, name, payload)`
 * sends a `plugin.request` server request to every window viewing that chat;
 * the window routes it here by (plugin id, name) — a plugin can only receive
 * requests its own Python half sent, because the backend stamps the sender's
 * id and this table is keyed by the id the loader gave the handler's plugin.
 */

/** What a handler receives for one request. */
export interface PluginRequest {
  /** The JSON the Python half passed as `payload`. */
  payload: unknown
  /** The chat the request belongs to (the backend's runtime session id). */
  sessionId: string
  /** True when THIS window shows that chat (its main view or a session
   *  tile). Every attached window receives the request; one that is not the
   *  right place to act should `decline()` so another window can answer. */
  windowShowsSession: boolean
  /** Leave the request to another window. Returns a value to `return` from the
   *  handler (`return request.decline()`). Once every attached window declined,
   *  the Python half gets `PluginClientRequestError(reason="unanswered")` at once. */
  decline: () => PluginRequestDeclined
}

declare const DECLINED: unique symbol

/** The marker `request.decline()` returns. */
export interface PluginRequestDeclined {
  readonly [DECLINED]: true
}

/** Return any JSON-encodable value (or a Promise of one); it becomes the
 *  Python call's return value. A throw answers the call with
 *  `PluginClientRequestError(reason="failed")` carrying the message. */
export type PluginRequestHandler = (request: PluginRequest) => unknown

const declinedMarker = Object.freeze({}) as PluginRequestDeclined

const handlers = new Map<string, PluginRequestHandler>()

const keyOf = (pluginId: string, name: string) => `${pluginId}\u0000${name}`

/** Register `handler` for `name` under `pluginId`; the returned disposer
 *  removes it (only if it is still the registered one). The last
 *  registration for a name wins, so a hot reload replaces the old handler. */
export function registerPluginRequestHandler(
  pluginId: string,
  name: string,
  handler: PluginRequestHandler
): () => void {
  if (typeof handler !== 'function') {
    throw new TypeError(`[plugin:${pluginId}] onRequest(${JSON.stringify(name)}) needs a handler function`)
  }

  const key = keyOf(pluginId, name)

  handlers.set(key, handler)

  return () => {
    if (handlers.get(key) === handler) {
      handlers.delete(key)
    }
  }
}

export type PluginRequestOutcome =
  | { kind: 'answer'; result: { error?: string; ok: boolean; value?: unknown } }
  | { kind: 'decline' }

/** Run the handler for one request. Never throws: a handler failure is an
 *  `ok: false` answer; a decline, or no handler here (the desktop half is off
 *  in this window), is `decline`, so a window that has it can still answer. */
export async function runPluginRequest(
  pluginId: string,
  name: string,
  request: Omit<PluginRequest, 'decline'>
): Promise<PluginRequestOutcome> {
  const handler = handlers.get(keyOf(pluginId, name))

  if (!handler) {
    return { kind: 'decline' }
  }

  try {
    const value = await handler({ ...request, decline: () => declinedMarker })

    if (value === declinedMarker) {
      return { kind: 'decline' }
    }

    // Normalised to JSON here, so a value the wire cannot carry fails as the
    // plugin's error instead of breaking the response frame.
    return {
      kind: 'answer',
      result: { ok: true, value: value === undefined ? null : JSON.parse(JSON.stringify(value)) }
    }
  } catch (error) {
    return { kind: 'answer', result: { error: error instanceof Error ? error.message : String(error), ok: false } }
  }
}
