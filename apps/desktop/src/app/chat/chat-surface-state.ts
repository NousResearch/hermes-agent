import { useStore } from '@nanostores/react'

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
