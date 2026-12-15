/**
 * `data-session-switching` — the supported hook for styling a chat switch.
 *
 * Core sets it on the chat surface root (`[data-chat-surface]`, one per pane:
 * the primary chat and every tile) while that surface is placing a transcript:
 * from the frame a routed session starts loading, or a different transcript
 * lands, until its rows are on screen and the restored scroll position has
 * settled. Theme CSS may target the attribute (hide the transcript while it is
 * set, fade it in when it goes); internal class names and the surface's inner
 * structure are not a contract.
 *
 * Several phases can hold the marker at once (the load, then the scroll
 * restore). Each holder releases only itself, and the attribute goes when the
 * last one does, so a phase ending can never clear another's mark mid-switch.
 *
 * Every holder also arms its own fallback timer. The scroll-restore settle loop
 * normally clears the last holder within a few frames, but a lost release
 * (unmounted observer, throttled rAF, a theme that reads the attribute) must
 * not strand the transcript behind a mask forever. Per-holder timers matter:
 * the load phase can outlive its window while the restore phase is already
 * holding, and one shared timer would reveal that later phase early.
 */
export const SESSION_SWITCHING_ATTRIBUTE = 'data-session-switching'

/**
 * `data-session-transcript` — the stored session id whose transcript the chat
 * surface shows, set only while it shows that transcript's rows (no session
 * loader, no failed-resume error, not suppressed by an unproven warm-cache
 * hold). Unlike the switching marker above it has no safety timer: a slow
 * `session.activate` or transcript read keeps it off. Read receipts wait for
 * it (`store/session-display.ts`), never for the styling marker alone.
 */
export const SESSION_TRANSCRIPT_ATTRIBUTE = 'data-session-transcript'

/** Upper bound one holder can keep the marker set, whatever happens to its owner. */
export const SESSION_SWITCHING_SAFETY_MS = 500

const holders = new WeakMap<Element, Set<symbol>>()

/** Mark the chat surface containing `from` as switching; returns the release. */
export function holdSessionSwitching(from: HTMLElement | null): () => void {
  const surface = from?.closest<HTMLElement>('[data-chat-surface]')

  if (!surface) {
    return () => {}
  }

  const held = holders.get(surface) ?? new Set<symbol>()
  const token = Symbol('session-switch')
  holders.set(surface, held)
  held.add(token)
  surface.setAttribute(SESSION_SWITCHING_ATTRIBUTE, 'true')

  let released = false
  let timer = 0

  const release = () => {
    if (released) {
      return
    }

    released = true
    window.clearTimeout(timer)

    if (!held.delete(token) || held.size > 0) {
      return
    }

    // A later hold may already own the surface; never let an older holder
    // clear the new phase's marker.
    if (holders.get(surface) === held) {
      holders.delete(surface)
      surface.removeAttribute(SESSION_SWITCHING_ATTRIBUTE)
    }
  }

  timer = window.setTimeout(release, SESSION_SWITCHING_SAFETY_MS)

  return release
}
