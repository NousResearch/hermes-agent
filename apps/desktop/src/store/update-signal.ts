/**
 * Whether this window has an update to tell the person about, for the target it would install (the
 * same choice as the palette's Update row): one derivation for every surface that signals it (the
 * rail's update row, the Settings entry's dot and the Settings home's update row, the notifications
 * tray). Null when there is nothing to say, so a surface that reads it adds no chrome while the
 * install is current. Hermes Cloud updates its own agents.
 */

import { computed } from 'nanostores'

import type { DesktopUpdateStage, DesktopUpdateStatus } from '@/global'
import { updateReleaseTag } from '@/lib/update-notes'
import { $cloudOwnsUpdates, updateTargetFor } from '@/store/cloud-updates'
import { $connection } from '@/store/session'
import { $backendUpdateApply, $backendUpdateStatus, $updateApply, $updateStatus, type UpdateTarget } from '@/store/updates'

export type UpdateSignal =
  /** An update is waiting to be installed. `version` names what it installs, when the check says. */
  | { phase: 'available'; target: UpdateTarget; news: string; version?: string }
  /** It finished downloading in the background: a restart applies it. */
  | { phase: 'ready'; target: UpdateTarget; news: string; version?: string }
  /** It is installing now. */
  | { phase: 'installing'; target: UpdateTarget; stage: DesktopUpdateStage }

export const $updateSignal = computed(
  [$connection, $cloudOwnsUpdates, $updateStatus, $backendUpdateStatus, $updateApply, $backendUpdateApply],
  (connection, cloudOwns, client, backend, clientApply, backendApply): null | UpdateSignal => {
    const target = updateTargetFor(connection)
    const apply = target === 'backend' ? backendApply : clientApply

    if (cloudOwns[target]) {
      return null
    }

    if (apply.applying || apply.stage === 'restart') {
      return { phase: 'installing', stage: apply.stage, target }
    }

    const status = target === 'backend' ? backend : client

    if (!status?.supported || status.error) {
      return null
    }

    if (!((status.behind ?? 0) > 0 || status.updateAvailable)) {
      return null
    }

    // What the update installs: a newer target is news again. Checks run at most daily in the
    // background (store/updates.ts), so a busy branch is news no more often than that.
    const news = status.targetSha ?? status.latestTag ?? 'available'
    const phase = status.prestageStatus === 'ready' ? 'ready' : 'available'

    return { news, phase, target, version: updateVersion(status) }
  }
)

/** The version an update installs: the staged build, the release it moves to, else the commit. A
 *  backend check names no commit (its `targetSha` is a `backend:<version>` news token), so a
 *  main-channel backend update has no version to show. */
function updateVersion(status: DesktopUpdateStatus): string | undefined {
  const prepared = status.preparedVersion?.replace(/^(\d)/, 'v$1')
  const sha = status.targetSha
  const commit = sha && /^[0-9a-f]{7,40}$/i.test(sha) ? sha.slice(0, 7) : undefined

  return prepared || updateReleaseTag(status) || commit
}
