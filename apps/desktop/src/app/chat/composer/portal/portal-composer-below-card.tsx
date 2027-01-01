import { useStore } from '@nanostores/react'
import type { ReadableAtom } from 'nanostores'

import { useApprovalOwnerOpen } from '@/app/shell/approval-owner'
import { useI18n } from '@/i18n'
import { $hudMode } from '@/store/hud'
import { $interfaceMode } from '@/store/interface-mode'

import type { ConversationStatus } from '../hooks/voice-conversation-status'
import { ComposerApprovalPill, useComposerApprovalMode } from '../workspace-controls'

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
 * The one thing that sits OUTSIDE the card, in the shell: the voice-level glow flush along the
 * card's bottom edge. Keeping it out here is what lets the card stay a single 52–54px bar with
 * `overflow: hidden` and crisp 12px corners.
 *
 * Simple mode has no status bar, so approvals running off would otherwise be invisible: an amber
 * `Approvals off` chip sits here, outside the card, and opens the same approval switcher the
 * Engineer status bar offers. Engineer renders nothing extra — its status bar already carries it.
 */
export function PortalComposerBelowCard({
  conversation,
  conversationActive,
  disabled,
  guidedChat,
  portal,
  profile
}: PortalComposerBelowCardProps) {
  const { t } = useI18n()
  const advanced = useStore($interfaceMode) === 'advanced'
  const hudMode = useStore($hudMode)
  const { mode: approvalMode, owner, yolo } = useComposerApprovalMode(profile)
  const ownerOpen = useApprovalOwnerOpen(owner)

  if (!portal || guidedChat) {
    return null
  }

  // Simple mode has no status bar: warn while approvals are off, and while the agent's gateway is
  // down, since its mode cannot be read then (an Off agent must not lose its warning to a drop).
  // A chat in YOLO asks for nothing either, whatever its agent's mode.
  const approvalsUnknown = approvalMode === null && !ownerOpen
  const approvalsOff = !advanced && !hudMode && (approvalMode === 'off' || approvalsUnknown || yolo)
  const approvalCopy = t.shell.approvalMode
  const approvalsOffLabel = yolo
    ? t.desktop.yoloSystem(true)
    : `${t.shell.statusbar.toggleApprovalMode} ${(approvalsUnknown ? approvalCopy.unread : approvalCopy.off).toLowerCase()}`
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
      {approvalsOff && (
        <div className="portal-composer-approvals" data-slot="portal-composer-simple-row">
          <ComposerApprovalPill disabled={disabled} profile={profile} triggerLabel={approvalsOffLabel} warning />
        </div>
      )}
    </>
  )
}
