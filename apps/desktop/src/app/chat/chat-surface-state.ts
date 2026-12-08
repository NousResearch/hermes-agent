import { isWatchWindow } from '@/store/windows'

import type { DragKind } from './hooks/use-file-drop-zone'
import { composerStaysMounted } from './thread-loading'

interface ShowChatBarOptions {
  resumeExhausted: boolean
}

// Hide the composer in the exhausted error state too: there's no live runtime
// to send to until a retry rebinds one. Watch windows are pure spectators of a
// subagent run driven elsewhere — no composer, transcript is read-only.
//
// A chat switch keeps it: the docked bar must not unmount and pop back in while
// the next transcript loads — see composerStaysMounted (HADESK-620).
export function useShowChatBar({ resumeExhausted }: ShowChatBarOptions): boolean {
  return composerStaysMounted({ hideComposer: resumeExhausted || isWatchWindow() })
}

// While a session drag targets one of the surface's EDGES or a tab strip, the
// zone overlay/caret owns the visual — the link overlay stands down.
export function dropOverlayKind(dragKind: DragKind, sessionDragging: boolean, sessionEdgeHover: boolean): DragKind {
  return dragKind === 'files' ? 'files' : sessionDragging && !sessionEdgeHover ? 'session' : null
}
