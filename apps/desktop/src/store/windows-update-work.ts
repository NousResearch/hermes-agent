import { atom } from 'nanostores'

import type { ResolvedOwner } from '@/api/client'
import type { UpdaterMechanismClient } from '@/global'
import { getUpdateActiveWork } from '@/hermes'
import type { UpdateActiveWorkUnit } from '@/types/hermes'

/** Windows installs the package only once the gateway running from it has exited, so Hermes stays closed until its
 *  work ends. Other installs keep that gateway, and Microsoft Store waits with the app still open. */
const CLOSES_UNTIL_IDLE: UpdaterMechanismClient = 'app-installer'
const CHECK_TIMEOUT_MS = 5_000

export const LOCAL_GATEWAY_OWNER: ResolvedOwner = { connectionId: 'local', profile: null }

/** What this machine's gateway is running, as last shown in the open updates dialog. */
export const $windowsUpdateWork = atom<readonly UpdateActiveWorkUnit[]>([])

let checkSeq = 0

export function clearWindowsUpdateWork(): void {
  checkSeq += 1
  $windowsUpdateWork.set([])
}

/** A gateway that is not running, or cannot say, never holds an update back. */
export async function checkWindowsUpdateWork(mechanism?: UpdaterMechanismClient): Promise<readonly UpdateActiveWorkUnit[]> {
  if (mechanism !== CLOSES_UNTIL_IDLE) {
    return []
  }

  const seq = ++checkSeq

  const work = await getUpdateActiveWork(LOCAL_GATEWAY_OWNER, { passive: true, timeoutMs: CHECK_TIMEOUT_MS }).then(
    response => response.active_work ?? [],
    () => []
  )

  if (seq === checkSeq) {
    $windowsUpdateWork.set(work)
  }

  return work
}
