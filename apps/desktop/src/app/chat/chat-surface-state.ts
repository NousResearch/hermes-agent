import { useStore } from '@nanostores/react'

import { $sessionTileDragging, $sessionTileEdgeHover } from '@/components/pane-shell/tree/store'
import { $webappSignedOut } from '@/store/boot'
import { isWatchWindow } from '@/store/windows'

import type { DragKind } from './hooks/use-file-drop-zone'

interface ShowChatBarOptions {
  resumeExhausted: boolean
}

// Hide the composer only in the exhausted error state (no live runtime to send
// to until a retry rebinds one), in watch windows (pure spectators of a
// subagent run driven elsewhere) and in a signed-out Webapp tab (its sign-in
// view covers the page and nothing it typed could reach the gateway; the thread
// drops its messages there too). A chat switch keeps it: the docked bar must
// not unmount and pop back in while the next transcript loads — that was the
// HADESK-620 flicker.
export function useShowChatBar({ resumeExhausted }: ShowChatBarOptions): boolean {
  const signedOut = useStore($webappSignedOut)

  return !(resumeExhausted || signedOut || isWatchWindow())
}

// While a session drag targets one of the surface's EDGES or a tab strip, the
// zone overlay/caret owns the visual — the link overlay stands down.
export function dropOverlayKind(dragKind: DragKind, sessionDragging: boolean, sessionEdgeHover: boolean): DragKind {
  return dragKind === 'files' ? 'files' : sessionDragging && !sessionEdgeHover ? 'session' : null
}

/** An empty composer slot: nothing said, nothing to resume, and not still hydrating. */
export function composerShowsEmpty(
  messagesEmpty: boolean,
  routedHasHistory: boolean,
  loadingSession: boolean
): boolean {
  return messagesEmpty && !routedHasHistory && !loadingSession
}

/** A drop target exists only on a mounted, writable composer. */
export function composerAcceptsDrops(showing: boolean, readOnly: boolean): boolean {
  return showing && !readOnly
}

/** Edges and tab strips own the drag visual. Subscribe to the derived booleans, not every
 *  pointer crossing in `$dropHint`: a chat surface renders its whole tile. */
export function useDropOverlayKind(dragKind: DragKind): DragKind {
  const sessionDragging = useStore($sessionTileDragging)
  const sessionEdgeHover = useStore($sessionTileEdgeHover)

  return dropOverlayKind(dragKind, sessionDragging, sessionEdgeHover)
}
