import { isProviderRemoved } from '@/hermes'
import { withTimeout } from '@/lib/with-timeout'

import type { ComposerModelSelection } from './composer-scope'

// A new chat waits for this: a machine that does not answer must not hold it back.
const CHECK_TIMEOUT_MS = 5_000

/** Whether a picked provider was removed from its agent's config: every new chat would fail with "Unknown
 *  provider", and nothing on screen says why (#171299). Releasing a pick sends the next message to the agent's
 *  default model, so only the agent's own "removed" counts. No answer, or an older machine, keeps the pick. */
export async function pickedProviderRemoved(
  owner: { connectionId: string; profile: string },
  pick: ComposerModelSelection
): Promise<boolean> {
  const provider = pick.provider.trim()

  if (pick.source !== 'manual' || !provider) {
    return false
  }

  try {
    return await withTimeout(isProviderRemoved(provider, owner), CHECK_TIMEOUT_MS, 'provider check timed out')
  } catch {
    return false
  }
}
