import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { hostHas } from '@/lib/host-capabilities'
import { $connection } from '@/store/session'
import { windowProfileOverride } from '@/store/windows'

/** Match the browser upload bridge's currentTarget; native pastes belong to the desktop host. */
export function pastedTextOwner() {
  if (hostHas('nativeHostFiles')) {
    return undefined
  }
  const connection = $connection.get()
  return {
    connectionId: connection?.connectionId ?? LOCAL_CONNECTION_ID,
    profile: connection?.profile?.trim() || windowProfileOverride()
  }
}
