import { useStore } from '@nanostores/react'

import { useI18n } from '@/i18n'
import { $approvalModes } from '@/store/approval-mode'
import { $interfaceMode } from '@/store/interface-mode'
import { $activeGatewayProfile } from '@/store/profile'

import { ComposerApprovalPill, ComposerWorkspaceControls } from '../workspace-controls'

interface PortalComposerSubrowProps {
  busy: boolean
  cwd?: null | string
  disabled: boolean
  onChangeCwd?: (cwd: string, sessionId?: string) => Promise<void>
  profile?: null | string
  sessionId?: null | string
}

/**
 * Under the CARD, never inside it (the card stays one 52–54px bar): Simple shows nothing but the
 * one thing worth saying — approvals are off — in amber with an icon AND words; Advanced keeps the
 * working folder and the approval mode line.
 */
export function PortalComposerSubrow({
  busy,
  cwd,
  disabled,
  onChangeCwd,
  profile,
  sessionId
}: PortalComposerSubrowProps) {
  const { t } = useI18n()
  const mode = useStore($interfaceMode)
  const activeProfile = useStore($activeGatewayProfile)
  const modes = useStore($approvalModes)
  const targetProfile = (profile || activeProfile || 'default').trim() || 'default'

  if (mode === 'advanced') {
    return (
      <div className="portal-composer-subrow portal-composer-meta" data-slot="portal-composer-engineer-row">
        <ComposerWorkspaceControls
          busy={busy}
          cwd={cwd}
          disabled={disabled}
          onChangeCwd={onChangeCwd}
          profile={profile}
          sessionId={sessionId}
        />
      </div>
    )
  }

  if ((modes[targetProfile] ?? 'smart') !== 'off') {
    return null
  }

  return (
    <div className="portal-composer-subrow portal-composer-meta" data-slot="portal-composer-simple-row">
      <ComposerApprovalPill disabled={disabled} profile={profile} triggerLabel={t.composer.approvalsOff} warning />
    </div>
  )
}
