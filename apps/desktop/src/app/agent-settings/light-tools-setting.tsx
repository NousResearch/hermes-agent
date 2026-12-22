import { useI18n } from '@/i18n'
import { userDeviceBridge } from '@/store/user-device'

import type { LightToolName } from '../../../electron/user-device/bridge-types'

import { LightDownloadRow, type LightDownloadStep } from './light-download-row'
import { lightToolsCopy } from './light-tools-copy'
import { useLightDownload } from './use-light-download'

const TOOL_LABEL: Record<LightToolName, string> = { 'cua-driver': 'cua-driver', git: 'Git Bash' }

/** Hermes Light: what this computer still needs before an agent can run commands or use apps on it.
 *  Offered once access is on (*offer*); what was downloaded stays removable after it is turned off. */
export function LightToolsSetting({ offer }: { offer: boolean }) {
  const act = userDeviceBridge()?.tools
  const { t, locale } = useI18n()
  const copy = lightToolsCopy(locale)
  // Turning access on can start unpacking the Git this build carries.
  const { request, state } = useLightDownload(act, offer)

  if (!act || !state || state.status === 'none') {
    return null
  }
  const hub = t.skills.hub
  const { installed, percent } = state
  // Access off: an install that did not finish is moot, but what is here can go.
  const removable = !offer && ['missing', 'cancelled', 'failed'].includes(state.status)
  if (removable && !installed.length) {
    return null
  }
  const status = removable ? 'installed' : state.status
  const tools = removable ? installed : state.tools
  const megabytes = removable ? 0 : state.megabytes
  const names = tools.map(tool => TOOL_LABEL[tool]).join(' + ')
  const only = tools[0] === 'git' ? copy.commands : copy.computerUse
  const steps: Record<Exclude<typeof status, 'none'>, LightDownloadStep> = {
    missing: ['', hub.install, 'install'],
    installing: [percent === undefined ? hub.installing : copy.downloading(percent), t.common.cancel, 'cancel'],
    cancelled: [copy.cancelled, t.common.retry, 'install'],
    failed: [copy.failed, t.common.retry, 'install'],
    // A chat keeps the tools it started with.
    installed: [copy.installed, t.common.remove, 'remove'],
    removing: [hub.uninstalling],
    removeFailed: [copy.removeFailed, t.common.retry, 'remove']
  }
  return (
    <LightDownloadRow
      description={megabytes ? copy.offer(names, megabytes) : names}
      failed={status === 'failed' || status === 'removeFailed'}
      onAction={action => void request(action)}
      step={steps[status]}
      title={tools.length > 1 ? copy.title : only}
    />
  )
}
