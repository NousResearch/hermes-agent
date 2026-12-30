import { getGlobalModelOptions } from '@/hermes'
import { findCatalogProvider } from '@/lib/model-options'
import { queryClient } from '@/lib/query-client'
import { withTimeout } from '@/lib/with-timeout'

import type { ComposerModelSelection } from './composer-scope'

// Resolvable without a row in the provider list: an endpoint named by the config or the pick itself, and the
// on-device runtime, which is listed only while a model is downloaded.
const NEVER_LISTED = new Set(['auto', 'custom', 'llama-cpp', 'llama.cpp', 'llamacpp', 'moa', 'openrouter'])

const CHECK_TIMEOUT_MS = 5_000

/** Whether the agent no longer has a picked provider (it was removed from its config): every new chat would fail
 *  with "Unknown provider", and nothing on screen says why (#171299). Only the full provider list, signed-out ones
 *  included, can say so: a provider missing from the picker may just need a sign-in, and a missing MODEL never
 *  counts. No answer keeps the pick. */
export async function pickedProviderRemoved(
  owner: { connectionId: string; profile: string },
  pick: ComposerModelSelection
): Promise<boolean> {
  const provider = pick.provider.trim()

  if (pick.source !== 'manual' || !provider || NEVER_LISTED.has(provider.toLowerCase())) {
    return false
  }

  try {
    const all = await withTimeout(
      queryClient.fetchQuery({
        queryKey: ['known-providers', owner.connectionId, owner.profile],
        queryFn: () => getGlobalModelOptions({ explicitOnly: false, includeUnconfigured: true }, owner),
        // Asked every time: the picker's own list can predate the removal.
        staleTime: 0
      }),
      CHECK_TIMEOUT_MS,
      'provider list timed out'
    )

    return Boolean(all?.providers?.length) && !findCatalogProvider(all.providers ?? [], provider)
  } catch {
    return false
  }
}
