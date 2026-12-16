// Which machine a project instructions owner names. A missing connection id is the legacy profile
// route, which a global remote mode or a per-profile remote override points at another machine, so
// it is never read as this machine by default (registryBackendScopeKey keeps the same split). The
// dialog's owner and the profile lifecycle both resolve it here, so they agree on whose drafts are
// whose. A leaf module: api/profiles imports it, so it must not reach the stores that import that.
import { $apiRequestLocalMode, $apiRequestScope } from '@/api/client'

import { $profileRemoteOverrides } from './profile-remote-override'

/** The concrete machine behind *connectionId* for *profile*: the id itself when there is one, else
 *  `'local'` only while the untagged route is this machine (a local route, no registry source in
 *  front, and no per-profile remote override for *profile*), else null: a remote reached that way
 *  never shares drafts or lifecycle with this machine's agent of the same name. */
export function concreteInstructionsConnection(
  connectionId: null | string | undefined,
  profile: null | string
): null | string {
  const id = connectionId?.trim()

  if (id) {
    return id
  }

  const key = profile?.trim() || 'default'
  const local =
    $apiRequestLocalMode.get() && !$apiRequestScope.get().connectionId && !$profileRemoteOverrides.get()[key]

  return local ? 'local' : null
}
