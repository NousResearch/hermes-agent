import { useStore } from '@nanostores/react'

import { useI18n } from '@/i18n'
import { $approvalModes } from '@/store/approval-mode'
import { $interfaceMode } from '@/store/interface-mode'
import { $activeGatewayProfile } from '@/store/profile'

import { ComposerApprovalPill } from '../workspace-controls'

interface PortalComposerSubrowProps {
  disabled: boolean
  profile?: null | string
}

/**
 * Under the CARD, never inside it (the card stays one 52–54px bar). Advanced renders nothing here:
 * its working folder and approval mode already live in the bottom status bar. Simple has no status
 * bar, so it shows nothing but the one thing worth saying — approvals are off — in amber with an
 * icon AND words.
 */
export function PortalComposerSubrow({ disabled, profile }: PortalComposerSubrowProps) {
  const { t } = useI18n()
  const mode = useStore($interfaceMode)
  const activeProfile = useStore($activeGatewayProfile)
  const modes = useStore($approvalModes)
  const targetProfile = (profile || activeProfile || 'default').trim() || 'default'

  if (mode === 'advanced') {
    return null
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
