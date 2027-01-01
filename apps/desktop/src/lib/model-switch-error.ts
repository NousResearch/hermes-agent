import type { ProfileScope } from '@/hermes'
import { translateNow } from '@/i18n'
import { providerDisplayName } from '@/lib/model-status-label'
import { notify, notifyError } from '@/store/notifications'
import { startManualProviderOAuth } from '@/store/onboarding'

/** Both immediate RPC refusals and next-turn receipts identify the refused provider in `field`.
 * `provider` on a receipt belongs to the committed model, NOT the failed pick. */
export function notifyModelSwitchError(error: unknown, fallback: string, scope?: ProfileScope) {
  const data = error && typeof error === 'object' && 'data' in error ? error.data : null
  const refusal = data && typeof data === 'object' ? data : {}
  const reason = 'reason' in refusal ? refusal.reason : error instanceof Error ? error.message : ''
  const detail = 'detail' in refusal && typeof refusal.detail === 'string' ? refusal.detail.trim() : ''

  if (reason === 'provider_reauth_required') {
    const provider = 'field' in refusal && typeof refusal.field === 'string' ? refusal.field.trim() : ''
    notify({
      kind: 'error',
      title: translateNow('shell.modelMenu.signInExpired', providerDisplayName(provider)),
      message: detail || translateNow('shell.modelMenu.sessionExpiredDetail'),
      action: provider
        ? {
            label: translateNow('shell.modelMenu.poolUnavailable'),
            onClick: () => startManualProviderOAuth(provider, scope)
          }
        : undefined
    })
  } else if (reason === 'model_resolution_failed' && detail) {
    notify({ kind: 'error', message: detail, title: fallback })
  } else {
    notifyError(error, fallback)
  }
}
