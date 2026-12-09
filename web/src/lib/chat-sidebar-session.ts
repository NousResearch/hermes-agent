/**
 * Session rules for the ChatSidebar sidecar (JSON-RPC over /api/ws).
 *
 * Pure helpers, kept out of the component file so it exports only components.
 */

/** Whether the sidecar creates its throwaway session on this socket: not when
 * the `gateway.ready` payload says `session_authority` (the gateway runs every
 * session and refuses `close_on_disconnect`). */
export function sidecarNeedsSession(readyPayload: unknown): boolean {
  return !(readyPayload && typeof readyPayload === 'object' &&
    (readyPayload as { session_authority?: unknown }).session_authority === true)
}
