import type { ReadableAtom } from 'nanostores'

import type { ConversationStatus } from '../hooks/use-voice-conversation'

import { PortalComposerSubrow } from './portal-subrow'
import { PortalVoiceGlow } from './portal-voice-strip'

/**
 * The portal shell's marker class (the shell's own box ships from the call site): it is the
 * stacking context the voice glow needs. `undefined` keeps classic byte-for-byte.
 */
export function portalShellClass(portal: boolean) {
  return portal ? 'portal-composer-shell' : undefined
}

interface PortalComposerBelowCardProps {
  conversation: {
    levelStore: ReadableAtom<number>
    muted: boolean
    status: ConversationStatus
  }
  conversationActive: boolean
  disabled: boolean
  guidedChat: boolean
  portal: boolean
  profile?: null | string
}

/**
 * The two things that sit OUTSIDE the card, in the shell: the voice-level glow flush along the
 * card's bottom edge, then the Simple-only approvals chip. Keeping them out here is what lets the
 * card stay a single 52–54px bar with `overflow: hidden` and crisp 12px corners.
 */
export function PortalComposerBelowCard({
  conversation,
  conversationActive,
  disabled,
  guidedChat,
  portal,
  profile
}: PortalComposerBelowCardProps) {
  if (!portal || guidedChat) {
    return null
  }

  return (
    <>
      {conversationActive && (
        <PortalVoiceGlow
          active={conversationActive}
          levelStore={conversation.levelStore}
          muted={conversation.muted}
          status={conversation.status}
        />
      )}
      <PortalComposerSubrow disabled={disabled} profile={profile} />
    </>
  )
}
