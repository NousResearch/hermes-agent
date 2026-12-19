import type { DesktopFsSessionScope } from '@/lib/desktop-fs'
import { profileScopeForSessionOwner, type SessionOwnerScope } from '@/store/session-request-router'

/**
 * The chat a `::preview` widget belongs to, named so its file read resolves on the
 * gateway that served that chat rather than the window's primary connection.
 *
 * A chat can be served by another gateway than the one the window is pointed at
 * (a local chat open in a window whose primary is remote, or the reverse), and its
 * agent writes the widget's HTML on ITS machine. An unscoped `readDesktopFileText`
 * falls back to `$connection` in `fsRoute()` and reads the wrong disk, which the
 * frame can only report as "file missing" — it degrades to the attachment card.
 * `generated-image-result.tsx` resolves the same origin for generated images.
 *
 * The owner resolver is injected so the mapping stays unit-testable without the
 * session store; callers pass `resolveSessionOwner`, which needs a STORED id. A
 * chat not stored yet names its live runtime session and takes the router's own
 * owner lookup from there.
 */
export async function inlinePreviewFileScope(
  storedId: null | string,
  runtimeId: null | string,
  resolveOwner: (id: string) => Promise<SessionOwnerScope>
): Promise<DesktopFsSessionScope | undefined> {
  if (!storedId) {
    return runtimeId ? { sessionId: runtimeId } : undefined
  }

  let scope: ReturnType<typeof profileScopeForSessionOwner>

  try {
    scope = profileScopeForSessionOwner(await resolveOwner(storedId))
  } catch {
    // An owner the registry cannot name still leaves the chat's id: the read
    // stays session-scoped, and the router resolves what it can from there.
    return { sessionId: storedId }
  }

  if (!scope) {
    return { sessionId: storedId }
  }

  return typeof scope === 'string'
    ? { sessionId: storedId, owner: { profile: scope } }
    : {
        sessionId: storedId,
        owner: { connectionId: scope.connectionId ?? undefined, profile: scope.profile ?? undefined }
      }
}
