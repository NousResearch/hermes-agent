import type { DesktopUpdateStatus } from '@/global'
import { cloudOwnsUpdates, updateTargetFor } from '@/store/cloud-updates'
import { $connection } from '@/store/session'
import { $backendUpdateStatus, $updateStatus, hasMultipleUpdateTargets } from '@/store/updates'

const isBehind = (status: DesktopUpdateStatus | null): boolean =>
  (status?.behind ?? 0) > 0 || Boolean(status?.updateAvailable)

/** Whether an update is waiting for what a generic "Update Hermes" action would update:
 *  either side on multi-target installs, else the active target. Cloud-owned targets never wait. */
export function updateWaiting(): boolean {
  const target = updateTargetFor($connection.get())

  if (cloudOwnsUpdates(target)) {
    return false
  }

  const client = $updateStatus.get()
  const backend = cloudOwnsUpdates('backend') ? null : $backendUpdateStatus.get()

  if (hasMultipleUpdateTargets()) {
    return isBehind(client) || isBehind(backend)
  }

  return isBehind(target === 'backend' ? backend : client)
}
