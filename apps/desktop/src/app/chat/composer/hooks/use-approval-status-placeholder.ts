import { useStore } from '@nanostores/react'

import { useApprovalOwnerOpen } from '@/app/shell/approval-owner'
import { useI18n } from '@/i18n'
import { $hudMode } from '@/store/hud'
import { $interfaceMode } from '@/store/interface-mode'
import { usePortalShell } from '@/store/shell-variant'

import { useComposerApprovalMode } from '../workspace-controls'

interface ApprovalStatusPlaceholderOptions {
  /** The composer's own connection line (Starting…, Reconnecting…, a sandbox transition). */
  connection: string
  guidedChat?: boolean
  profile?: null | string
}

/**
 * Simple mode has no status bar, so while the agent's gateway is down its approval mode can't be
 * read, and an Off agent must not look like it has approvals on (#168338). Say so in the empty
 * composer instead of mounting a row that moves the layout. The warning comes first so a narrow
 * composer clips the connection detail, not the warning.
 */
export function useApprovalStatusPlaceholder({
  connection,
  guidedChat,
  profile
}: ApprovalStatusPlaceholderOptions): string | undefined {
  const { t } = useI18n()
  const portal = usePortalShell()
  const advanced = useStore($interfaceMode) === 'advanced'
  const hudMode = useStore($hudMode)
  const { mode, owner } = useComposerApprovalMode(profile)
  const ownerOpen = useApprovalOwnerOpen(owner)
  const unknown = portal && !guidedChat && !advanced && !hudMode && mode === null && !ownerOpen
  const copy = t.shell.approvalMode

  return unknown ? `${copy.ariaLabel(copy.unread)} · ${connection}` : undefined
}
