import { requestDesktopOnboardingForCredentialWarning } from '@/store/onboarding'
import { reconcileRuntimeInfoPending } from '@/store/pending-submissions'
import type { SessionOwnerScope } from '@/store/session-request-router'
import { reportBackendContract, reportInstallMethodWarning } from '@/store/updates'
import type { SessionRuntimeInfo } from '@/types/hermes'

import { reconcileOwnerApprovalMode } from './runtime-owner'

/** Session-independent side effects of one runtime info snapshot. */
export function reportRuntimeInfoAppState(info: SessionRuntimeInfo, owner: SessionOwnerScope): void {
  if (info.stored_session_id) {
    reconcileRuntimeInfoPending(info.stored_session_id, info)
  }

  // App/profile-level reporting is session-independent — a tile's runtime
  // reports backend skew and credential warnings just as usefully.
  reportBackendContract(info.desktop_contract, info.desktop_protocol)

  reconcileOwnerApprovalMode(info, owner)

  requestDesktopOnboardingForCredentialWarning(info.credential_warning)

  reportInstallMethodWarning(info.install_warning)
}
