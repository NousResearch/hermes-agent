/**
 * Which group chats this window has open, and which hidden member session belongs to which one.
 *
 * A bot in a gateway-run group chat works in a session no window shows, so its preview requests name the
 * group chat instead (`gateway/room_windows.py`). The room view reports itself here; the preview stores ask
 * whether the member's group chat is open and whether it is the one the user is looking at.
 */

const views = new Map<string, { visible: boolean }[]>()
const roomBySession = new Map<string, { key: string; roomId: string }>()

/** A mounted view of `roomId`; `visible` = in front, not a background tab. Returns its removal. */
export function trackRoomView(roomId: string, visible: boolean): () => void {
  const view = { visible }
  views.set(roomId, [...(views.get(roomId) ?? []), view])

  return () => {
    views.set(
      roomId,
      (views.get(roomId) ?? []).filter(other => other !== view)
    )
  }
}

/** `sessionId` is a member's session of `roomId`; `profile` and `connectionId` are the member's own. */
export function noteRoomMemberSession(sessionId: string, roomId: string, profile = '', connectionId = ''): void {
  roomBySession.set(sessionId, { key: JSON.stringify([roomId, profile, connectionId]), roomId })
}

/** Who a member's pages belong to: its group chat, agent and machine. Undefined for any other session. */
export const roomPageOwner = (...sessionIds: (null | string)[]): string | undefined =>
  sessionIds.map(id => roomBySession.get(id ?? '')?.key).find(Boolean)

/** A member's session is named by its stored id from the start; null for any other session. */
export const roomMemberStoredId = (sessionId: string): null | string =>
  roomBySession.has(sessionId) ? sessionId : null

const viewsFor = (sessionId: string) => views.get(roomBySession.get(sessionId)?.roomId ?? '') ?? []

/** This window has the member's group chat open, in front or as a background tab. */
export const roomMemberIsOpen = (sessionId: string): boolean => viewsFor(sessionId).length > 0

/** The member's group chat is the one in front. */
export const roomMemberIsInFront = (sessionId: string): boolean => viewsFor(sessionId).some(view => view.visible)
