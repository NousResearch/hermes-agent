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
  busy: boolean
  conversation: {
    levelStore: ReadableAtom<number>
    muted: boolean
    status: ConversationStatus
  }
  conversationActive: boolean
  cwd?: null | string
  disabled: boolean
  guidedChat: boolean
  onChangeCwd?: (cwd: string, sessionId?: string) => Promise<void>
  portal: boolean
  profile?: null | string
  sessionId?: null | string
}

/**
 * The two things that sit OUTSIDE the card, in the shell: the voice-level glow flush along the
 * card's bottom edge, then the Engineer/Simple sub-row. Keeping them out here is what lets the card
 * stay a single 52–54px bar with `overflow: hidden` and crisp 12px corners.
 */
export function PortalComposerBelowCard({
  busy,
  conversation,
  conversationActive,
  cwd,
  disabled,
  guidedChat,
  onChangeCwd,
  portal,
  profile,
  sessionId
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
      <PortalComposerSubrow
        busy={busy}
        cwd={cwd}
        disabled={disabled}
        onChangeCwd={onChangeCwd}
        profile={profile}
        sessionId={sessionId}
      />
    </>
  )
}
