import { useI18n } from '@/i18n'
import { userDeviceBridge } from '@/store/user-device'

import { LightDownloadRow, type LightDownloadStep } from './light-download-row'
import { lightRipgrepCopy } from './light-ripgrep-copy'
import { useLightDownload } from './use-light-download'

export function LightRipgrepSetting() {
  const act = userDeviceBridge()?.ripgrep
  const { t, locale } = useI18n()
  const copy = lightRipgrepCopy(locale)
  const { request, state } = useLightDownload(act)

  if (!act) {
    return null
  }
  const hub = t.skills.hub
  const status = state?.status ?? (state === null ? 'error' : 'loading')
  const rows: Record<typeof status, LightDownloadStep> = {
    loading: [t.common.loading],
    error: [t.common.failed, t.common.retry, 'state'],
    unavailable: [copy.unavailable],
    missing: ['', hub.install, 'install'],
    installing: [hub.installing, t.common.cancel, 'cancel'],
    cancelled: [copy.cancelled, t.common.retry, 'install'],
    failed: [copy.failed, t.common.retry, 'install'],
    invalid: [copy.invalid, t.common.remove, 'remove'],
    installed: [hub.installed, t.common.remove, 'remove'],
    removing: [hub.uninstalling],
    removeFailed: [t.common.failed, t.common.retry, 'remove']
  }
  const failed = ['error', 'failed', 'invalid', 'removeFailed'].includes(status)
  return (
    <LightDownloadRow
      description={status === 'unavailable' ? null : copy.description}
      failed={failed}
      onAction={action => void request(action)}
      step={rows[status]}
      title={`ripgrep${state?.version ? ` ${state.version}` : ''}`}
    />
  )
}
