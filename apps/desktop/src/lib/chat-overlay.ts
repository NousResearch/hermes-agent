import { createContext, useContext, useLayoutEffect } from 'react'

export const CHAT_OVERLAY_AREA = 'chat.overlay'

export interface ChatOverlaySession {
  busy: boolean
  focused: boolean
  landing: boolean
  sessionId: string | null
}

export type ChatOverlayActivity = { type: 'input' | 'leave' } | { type: 'pointer'; x: number; y: number }

export interface ChatTextEffect {
  /** Defaults to a word ripple. Older hosts ignore the mode. */
  mode?: 'ripple' | 'scatter'
  x: number
  y: number
  radius?: number
  durationMs?: number
}

/** Geometry is in local CSS pixels, from the top left of this chat's layer. */
export interface ChatOverlay extends ChatOverlaySession {
  width: number
  height: number
  /** Topmost visible edge of the composer, including its status drawer. */
  composer: { left: number; top: number; width: number }
  scrolledUp: boolean
  focusComposer(): void
  onActivity(listener: (activity: ChatOverlayActivity) => void): () => void
  playTextEffect(options: ChatTextEffect): () => void
}

interface OverlayContext {
  chat: ChatOverlay
  reserve: (pixels: number) => () => void
}

export const ChatOverlayContext = createContext<OverlayContext | null>(null)

/** Only inside a chat.overlay render. The largest active request wins, up to 120 CSS px. */
export function useChatOverlay(clearance = 0): ChatOverlay {
  const context = useContext(ChatOverlayContext)
  const reserve = context?.reserve
  useLayoutEffect(() => reserve?.(clearance), [clearance, reserve])
  if (!context) {
    throw new Error('useChatOverlay requires a chat.overlay contribution')
  }
  return context.chat
}
